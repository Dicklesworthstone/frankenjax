#![forbid(unsafe_code)]

use fj_api::{AbstractValue, ShapedArray, TracerRef, compose, jit, make_jaxpr_fallible};
use fj_core::{DType, Jaxpr, Literal, Shape, TensorValue, Transform, Value};
use serde::Deserialize;

// Frozen from JAX 0.9.2 on CPU with jax_enable_x64=True and complex128 inputs:
//   packed, pivots, permutation = jax.lax.linalg.lu(a)
//   loss(a) = sum(weights * real(packed * conj(packed)))
//   jvp = jax.jvp(lambda a: jax.lax.linalg.lu(a)[0], (a,), (direction,))[1]
//   gradient = jax.grad(loss)(a)
//   hvp = jax.jvp(jax.grad(loss), (a,), (direction,))[1]
// The capture also checked HVPs against central differences (max error < 7e-11).
// Arrays are flattened in row-major order; complex entries are [real, imaginary].
const ORACLE: &str = r#"[
  {
    "shape": [3, 3],
    "a": [[0.4, 0.2], [1.2, -0.1], [-0.3, 0.4], [3.0, -0.6], [0.5, 0.8], [2.0, 0.3], [0.7, 0.1], [2.2, -0.5], [1.5, 0.2]],
    "direction": [[0.2, 0.3], [-0.4, 0.1], [0.6, -0.2], [0.1, -0.5], [0.7, 0.4], [-0.3, 0.2], [-0.6, 0.1], [0.2, -0.3], [0.5, 0.6]],
    "weights": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    "packed": [
      [3.0, -0.6], [0.5, 0.8], [2.0, 0.3],
      [0.2179487179487179, 0.07692307692307691], [2.152564102564103, -0.7128205128205127], [1.0871794871794873, -0.019230769230769162],
      [0.11538461538461538, 0.08974358974358973], [0.5411691857589899, 0.0690232681846327], [-1.0935215622389654, 0.12126385431514913]
    ],
    "pivots": [1, 2, 2],
    "permutation": [1, 2, 0],
    "jvp": [
      [0.09999999999999999, -0.4999999999999999], [0.7, 0.40000000000000013], [-0.29999999999999993, 0.20000000000000007],
      [-0.22452333990795525, 0.02218934911242603], [0.20821827744904675, -0.2725016436554898], [1.0364727153188689, 0.6024654832347138],
      [0.02366863905325447, 0.12097304404996709], [-0.21193079814947563, -0.049414010818490034], [0.3535528647718595, -0.7931307085062695]
    ],
    "loss": 6.985092407628043,
    "gradient": [
      [1.2299051520706432, 0.1379422122071596], [1.2478067065898124, 0.4545631657032195], [-1.9683388120301375, -0.21827493776726845],
      [0.6836758973788821, 0.35959747758969035], [-0.20271076599585683, -0.6834558777900168], [0.9156241457351465, -0.219688793185296],
      [-1.3967726778359473, -1.1858107740787711], [1.5086649984674767, 0.38069723760934077], [2.3547536472520574, 0.2770617711210073]
    ],
    "hvp": [
      [-0.5234730996968228, -1.2085172846331722], [0.16804367891791527, 0.1470168578800724], [0.6363951565893471, 1.427635275311285],
      [-0.26959859437889455, -0.11125743932105686], [0.5920279066255072, -0.4041294524666842], [0.17133061447333642, 0.232703266302989],
      [-0.43711794733131554, 0.2019078658082552], [0.3694126826423133, 0.33933679508265147], [0.5915440868219728, -1.6829995700764995]
    ]
  },
  {
    "shape": [3, 2],
    "a": [[0.4, 0.2], [1.2, -0.1], [3.0, -0.6], [0.5, 0.8], [0.7, 0.1], [2.2, -0.5]],
    "direction": [[0.2, 0.3], [-0.4, 0.1], [0.1, -0.5], [0.7, 0.4], [-0.6, 0.1], [0.2, -0.3]],
    "weights": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    "packed": [
      [3.0, -0.6], [0.5, 0.8],
      [0.2179487179487179, 0.07692307692307691], [2.152564102564103, -0.7128205128205127],
      [0.11538461538461538, 0.08974358974358973], [0.5411691857589899, 0.0690232681846327]
    ],
    "pivots": [1, 2],
    "permutation": [1, 2, 0],
    "jvp": [
      [0.09999999999999999, -0.4999999999999999], [0.7, 0.40000000000000013],
      [-0.22452333990795525, 0.02218934911242603], [0.20821827744904675, -0.2725016436554898],
      [0.02366863905325447, 0.12097304404996709], [-0.21193079814947563, -0.049414010818490034]
    ],
    "loss": 3.375944500867083,
    "gradient": [
      [0.02782412177372885, -0.10913749090569003], [0.28335736756583774, 0.055354923970095025],
      [0.54207361094554, 0.24090078720684704], [-0.1304006857666735, -0.5862752928797572],
      [0.02372056251896245, -0.5167715418536905], [1.5725277839293947, 0.5207417795501745]
    ],
    "hvp": [
      [0.0024515541827630424, -0.04210509753797141], [-0.15481385607405013, 0.006797364209753779],
      [-0.007816736443866129, 0.10068002003271706], [0.6152159040816774, -0.17880623831045667],
      [-0.14795259496378285, -0.46798729607494666], [0.3081411309456865, 0.2507417864210713]
    ]
  },
  {
    "shape": [2, 3],
    "a": [[0.4, 0.2], [1.2, -0.1], [-0.3, 0.4], [3.0, -0.6], [0.5, 0.8], [2.0, 0.3]],
    "direction": [[0.2, 0.3], [-0.4, 0.1], [0.6, -0.2], [0.1, -0.5], [0.7, 0.4], [-0.3, 0.2]],
    "weights": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    "packed": [
      [3.0, -0.6], [0.5, 0.8], [2.0, 0.3],
      [0.11538461538461538, 0.08974358974358973], [1.214102564102564, -0.23717948717948717], [-0.5038461538461538, 0.18589743589743596]
    ],
    "pivots": [1, 1],
    "permutation": [1, 0],
    "jvp": [
      [0.09999999999999999, -0.4999999999999999], [0.7, 0.39999999999999997], [-0.30000000000000004, 0.19999999999999998],
      [0.02366863905325444, 0.1209730440499671], [-0.35992767915844837, -0.08839579224194605], [0.6415187376725838, -0.44520052596975673]
    ],
    "loss": 3.287747863247863,
    "gradient": [
      [0.2961965811965812, -0.11880341880341874], [1.214102564102564, 0.23717948717948711], [-0.6046153846153846, -0.22307692307692314],
      [0.5551616261231647, 0.10712634231865001], [0.08119658119658124, -0.45632478632478635], [1.2497435897435898, -0.1]
    ],
    "hvp": [
      [-0.5586363138286214, -0.6417773394696469], [-0.35992767915844837, 0.088395792241946], [0.7698224852071006, 0.534240631163708],
      [0.0054800527655557325, 0.1911653728147811], [0.3294192417269338, -0.29038571115494194], [-0.23355687047994744, -0.17230769230769227]
    ]
  }
]"#;

#[derive(Deserialize)]
struct OracleCase {
    shape: [u32; 2],
    a: Vec<[f64; 2]>,
    direction: Vec<[f64; 2]>,
    weights: Vec<f64>,
    packed: Vec<[f64; 2]>,
    pivots: Vec<i32>,
    permutation: Vec<i32>,
    jvp: Vec<[f64; 2]>,
    loss: f64,
    gradient: Vec<[f64; 2]>,
    hvp: Vec<[f64; 2]>,
}

fn array(dtype: DType, shape: &[u32], values: &[[f64; 2]]) -> Value {
    let elements = values
        .iter()
        .map(|&[re, im]| match dtype {
            DType::Complex64 => Literal::from_complex64(re as f32, im as f32),
            DType::Complex128 => Literal::from_complex128(re, im),
            _ => unreachable!(),
        })
        .collect();
    Value::Tensor(
        TensorValue::new(
            dtype,
            Shape {
                dims: shape.to_vec(),
            },
            elements,
        )
        .unwrap(),
    )
}

fn lu_program(dtype: DType, case: &OracleCase, weighted_loss: bool) -> Jaxpr {
    make_jaxpr_fallible(
        |inputs| {
            let (packed, pivots, permutation) = inputs[0].lu()?;
            if !weighted_loss {
                return Ok(vec![packed, pivots, permutation]);
            }
            let weights = case.weights.iter().map(|&w| [w, 0.0]).collect::<Vec<_>>();
            let weights = TracerRef::constant(array(dtype, &case.shape, &weights))?;
            Ok(vec![
                packed
                    .mul_op(&packed.conj()?)?
                    .mul_op(&weights)?
                    .real()?
                    .reduce_sum(None)?,
            ])
        },
        vec![ShapedArray {
            dtype,
            shape: Shape {
                dims: case.shape.to_vec(),
            },
        }],
    )
    .unwrap()
    .into_executable_jaxpr()
}

fn check(
    value: &Value,
    dtype: DType,
    shape: &[u32],
    expected: &[[f64; 2]],
    tolerance: f64,
    label: &str,
) {
    assert_eq!(value.dtype(), dtype, "{label}");
    let elements = match value {
        Value::Scalar(literal) => {
            assert!(shape.is_empty(), "{label}");
            std::slice::from_ref(literal)
        }
        Value::Tensor(tensor) => {
            assert_eq!(tensor.shape.dims, shape, "{label}");
            tensor.validate_dtype_consistency().unwrap();
            tensor.elements.as_slice()
        }
    };
    assert_eq!(elements.len(), expected.len(), "{label}");
    for (index, (literal, expected)) in elements.iter().zip(expected).enumerate() {
        let (re, im) = literal
            .as_complex128()
            .or_else(|| {
                literal
                    .as_complex64()
                    .map(|(r, i)| (f64::from(r), f64::from(i)))
            })
            .unwrap_or_else(|| (literal.as_f64().unwrap(), 0.0));
        for (actual, expected) in [re, im].into_iter().zip(expected) {
            assert!(
                (actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
                "{label} {dtype:?} {shape:?}[{index}]: {actual} != {expected}"
            );
        }
    }
}

#[test]
fn complex_lu_primal_jvp_jit_grad_and_hvp_match_frozen_jax() {
    let cases: Vec<OracleCase> = serde_json::from_str(ORACLE).unwrap();
    for dtype in [DType::Complex64, DType::Complex128] {
        // Complex64 rounds the captured complex128 inputs and every arithmetic step.
        let (real_dtype, tolerance) = if dtype == DType::Complex64 {
            (DType::F32, 2e-5)
        } else {
            (DType::F64, 1e-10)
        };
        for case in &cases {
            let input = array(dtype, &case.shape, &case.a);
            let direction = array(dtype, &case.shape, &case.direction);
            let avals = [AbstractValue {
                dtype,
                shape: Shape {
                    dims: case.shape.to_vec(),
                },
            }];
            let decomposition = lu_program(dtype, case, false);
            let jvp = fj_api::build_jvp_jaxpr_with_avals(&decomposition, &avals).unwrap();
            let outputs = jit(jvp)
                .call(vec![input.clone(), direction.clone()])
                .unwrap();
            assert_eq!(outputs.len(), 6);
            check(
                &outputs[0],
                dtype,
                &case.shape,
                &case.packed,
                tolerance,
                "packed LU",
            );
            check(
                &outputs[3],
                dtype,
                &case.shape,
                &case.jvp,
                tolerance,
                "LU JVP",
            );
            for (index, expected) in [&case.pivots, &case.permutation].into_iter().enumerate() {
                let expected = expected
                    .iter()
                    .map(|&i| [f64::from(i), 0.0])
                    .collect::<Vec<_>>();
                let shape = [expected.len() as u32];
                check(
                    &outputs[index + 1],
                    DType::I32,
                    &shape,
                    &expected,
                    0.0,
                    "LU indices",
                );
                check(
                    &outputs[index + 4],
                    DType::I32,
                    &shape,
                    &vec![[0.0, 0.0]; expected.len()],
                    0.0,
                    "LU index tangent",
                );
            }

            let loss = lu_program(dtype, case, true);
            let value = jit(loss.clone()).call(vec![input.clone()]).unwrap();
            check(
                &value[0],
                real_dtype,
                &[],
                &[[case.loss, 0.0]],
                tolerance,
                "weighted factor loss",
            );
            let gradient = compose(loss.clone(), vec![Transform::Jit, Transform::Grad])
                .with_finite_diff_grad_fallback(false)
                .call_with_evidence(vec![input.clone()])
                .unwrap();
            gradient.composition_proof.verify().unwrap();
            // JAX's complex gradient uses df = Re(sum(gradient * direction)).
            check(
                &gradient.outputs[0],
                dtype,
                &case.shape,
                &case.gradient,
                tolerance,
                "jit(grad) weighted factor loss",
            );
            let hvp = fj_api::build_hvp_jaxpr_with_avals(&loss, &[0], &avals).unwrap();
            let curvature = jit(hvp).call(vec![input, direction]).unwrap();
            check(
                &curvature[0],
                dtype,
                &case.shape,
                &case.hvp,
                tolerance,
                "weighted factor HVP",
            );
        }
    }
}
