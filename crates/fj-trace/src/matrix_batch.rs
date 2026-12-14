//! Shape-driven lowering of trailing-matrix batches into ordinary scoped IR.

use super::{ShapedArray, TraceError};
use fj_core::{Atom, DType, Equation, Jaxpr, Literal, MatrixBatchPlan, Primitive, Shape, VarId};
use std::collections::BTreeMap;

fn plan(
    primitive: Primitive,
    inputs: &[ShapedArray],
    params: &BTreeMap<String, String>,
) -> Result<Option<MatrixBatchPlan>, TraceError> {
    if !matches!(
        primitive,
        Primitive::Cholesky
            | Primitive::Qr
            | Primitive::Lu
            | Primitive::Svd
            | Primitive::Eigh
            | Primitive::Eig
            | Primitive::Solve
            | Primitive::TriangularSolve
            | Primitive::Det
            | Primitive::Slogdet
    ) {
        return Ok(None);
    }
    let inputs = inputs
        .iter()
        .map(|input| fj_core::AbstractValue {
            dtype: input.dtype,
            shape: input.shape.clone(),
        })
        .collect::<Vec<_>>();
    MatrixBatchPlan::for_primitive(primitive, &inputs, params)
        .map_err(|detail| TraceError::ShapeInferenceFailed { primitive, detail })
}

pub(super) fn output_avals(
    primitive: Primitive,
    inputs: &[ShapedArray],
    params: &BTreeMap<String, String>,
) -> Result<Option<Vec<ShapedArray>>, TraceError> {
    Ok(plan(primitive, inputs, params)?
        .filter(|plan| !plan.batch_shape.dims.is_empty())
        .map(|plan| {
            plan.output_avals()
                .into_iter()
                .map(|output| ShapedArray {
                    dtype: output.dtype,
                    shape: output.shape,
                })
                .collect()
        }))
}

fn csv(dims: &[u32]) -> String {
    dims.iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

fn zero(dtype: DType) -> Literal {
    match dtype {
        DType::Bool => Literal::Bool(false),
        DType::I32 => Literal::I32(0),
        DType::I64 => Literal::I64(0),
        DType::U32 => Literal::U32(0),
        DType::U64 => Literal::U64(0),
        DType::BF16 => Literal::from_bf16_f32(0.0),
        DType::F16 => Literal::from_f16_f32(0.0),
        DType::F32 => Literal::from_f32(0.0),
        DType::F64 => Literal::from_f64(0.0),
        DType::Complex64 => Literal::from_complex64(0.0, 0.0),
        DType::Complex128 => Literal::from_complex128(0.0, 0.0),
    }
}

struct Builder {
    next_var: u32,
    equations: Vec<Equation>,
}

impl Builder {
    fn fresh(&mut self) -> Result<VarId, TraceError> {
        let var = VarId(self.next_var);
        self.next_var = self
            .next_var
            .checked_add(1)
            .ok_or(TraceError::CompositionViolation)?;
        Ok(var)
    }

    fn emit(
        &mut self,
        primitive: Primitive,
        inputs: Vec<Atom>,
        params: BTreeMap<String, String>,
    ) -> Result<VarId, TraceError> {
        let output = self.fresh()?;
        self.equations.push(Equation {
            primitive,
            inputs: inputs.into_iter().collect(),
            outputs: smallvec::smallvec![output],
            params,
            effects: Vec::new(),
            sub_jaxprs: Vec::new(),
        });
        Ok(output)
    }

    fn reshape(&mut self, input: Atom, shape: &Shape) -> Result<VarId, TraceError> {
        self.emit(
            Primitive::Reshape,
            vec![input],
            BTreeMap::from([("new_shape".to_owned(), csv(&shape.dims))]),
        )
    }
}

/// Lower a batched matrix primitive to broadcasting, reshapes, and one scan.
///
/// The result accepts the original operands in order and returns the primitive's
/// outputs with all leading batch dimensions restored. Each scan invocation
/// operates on an ordinary matrix (or vector right-hand side), so differentiation
/// and nested transforms reuse the same local numerical rules as unbatched calls.
/// The graph size is independent of the number of matrices. Empty batches produce
/// typed empty outputs directly and never evaluate a fabricated matrix.
///
/// Returns `None` for other primitives and for an ordinary unbatched matrix call.
pub fn lower_matrix_batch_primitive(
    primitive: Primitive,
    inputs: &[ShapedArray],
    params: &BTreeMap<String, String>,
) -> Result<Option<Jaxpr>, TraceError> {
    let Some(plan) = plan(primitive, inputs, params)? else {
        return Ok(None);
    };
    if plan.batch_shape.dims.is_empty() {
        return Ok(None);
    }
    let count = plan
        .batch_shape
        .element_count()
        .and_then(|count| u32::try_from(count).ok())
        .ok_or_else(|| TraceError::ShapeInferenceFailed {
            primitive,
            detail: "matrix batch is too large for a flattened index axis".to_owned(),
        })?;
    let input_count = u32::try_from(inputs.len()).map_err(|_| TraceError::CompositionViolation)?;
    let invars = (0..input_count).map(VarId).collect::<Vec<_>>();
    let mut builder = Builder {
        next_var: input_count,
        equations: Vec::new(),
    };
    let output_avals = plan.output_avals();
    if count == 0 {
        let mut outvars = Vec::with_capacity(output_avals.len());
        for output in output_avals {
            outvars.push(builder.emit(
                Primitive::BroadcastInDim,
                vec![Atom::Lit(zero(output.dtype))],
                BTreeMap::from([
                    ("shape".to_owned(), csv(&output.shape.dims)),
                    ("broadcast_dimensions".to_owned(), String::new()),
                ]),
            )?);
        }
        return Ok(Some(Jaxpr::new(
            invars,
            Vec::new(),
            outvars,
            builder.equations,
        )));
    }

    let mut captures = Vec::with_capacity(inputs.len());
    for (index, input) in inputs.iter().enumerate() {
        let core = &plan.input_core_shapes[index];
        let mut target = plan.batch_shape.clone();
        target.dims.extend_from_slice(&core.dims);
        let mut operand = Atom::Var(invars[index]);
        if input.shape != target {
            let offset = target
                .rank()
                .checked_sub(input.shape.rank())
                .ok_or(TraceError::CompositionViolation)?;
            let dimensions = (offset..target.rank())
                .map(|dimension| dimension.to_string())
                .collect::<Vec<_>>()
                .join(",");
            operand = Atom::Var(builder.emit(
                Primitive::BroadcastInDim,
                vec![operand],
                BTreeMap::from([
                    ("shape".to_owned(), csv(&target.dims)),
                    ("broadcast_dimensions".to_owned(), dimensions),
                ]),
            )?);
        }
        let flat = Shape {
            dims: std::iter::once(count)
                .chain(core.dims.iter().copied())
                .collect(),
        };
        captures.push(builder.reshape(operand, &flat)?);
    }

    let mut body = Builder {
        next_var: input_count + 1,
        equations: Vec::new(),
    };
    let index_var = VarId(input_count);
    let mut lane_inputs = Vec::with_capacity(inputs.len());
    for (index, core) in plan.input_core_shapes.iter().enumerate() {
        let mut slice_inputs = vec![Atom::Var(invars[index]), Atom::Var(index_var)];
        slice_inputs.extend((0..core.rank()).map(|_| Atom::Lit(Literal::I64(0))));
        let slice_shape = Shape {
            dims: std::iter::once(1)
                .chain(core.dims.iter().copied())
                .collect(),
        };
        let sliced = body.emit(
            Primitive::DynamicSlice,
            slice_inputs,
            BTreeMap::from([("slice_sizes".to_owned(), csv(&slice_shape.dims))]),
        )?;
        lane_inputs.push(Atom::Var(body.reshape(Atom::Var(sliced), core)?));
    }
    let lane_outputs = (0..output_avals.len())
        .map(|_| body.fresh())
        .collect::<Result<Vec<_>, _>>()?;
    body.equations.push(Equation {
        primitive,
        inputs: lane_inputs.into_iter().collect(),
        outputs: lane_outputs.iter().copied().collect(),
        params: params.clone(),
        effects: Vec::new(),
        sub_jaxprs: Vec::new(),
    });
    let body = Jaxpr::new(
        vec![index_var],
        invars.clone(),
        lane_outputs,
        body.equations,
    );
    let indices = builder.emit(
        Primitive::Iota,
        Vec::new(),
        BTreeMap::from([
            ("length".to_owned(), count.to_string()),
            ("dtype".to_owned(), "I64".to_owned()),
        ]),
    )?;
    let scanned = (0..output_avals.len())
        .map(|_| builder.fresh())
        .collect::<Result<Vec<_>, _>>()?;
    builder.equations.push(Equation {
        primitive: Primitive::Scan,
        inputs: captures
            .into_iter()
            .chain([indices])
            .map(Atom::Var)
            .collect(),
        outputs: scanned.iter().copied().collect(),
        params: BTreeMap::from([("num_carry".to_owned(), "0".to_owned())]),
        effects: Vec::new(),
        sub_jaxprs: vec![body],
    });
    let mut outvars = Vec::with_capacity(output_avals.len());
    for (output, aval) in scanned.into_iter().zip(output_avals) {
        outvars.push(builder.reshape(Atom::Var(output), &aval.shape)?);
    }
    Ok(Some(Jaxpr::new(
        invars,
        Vec::new(),
        outvars,
        builder.equations,
    )))
}
