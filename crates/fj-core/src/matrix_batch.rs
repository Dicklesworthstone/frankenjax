//! Shared trailing-matrix layouts for tracing, execution, and differentiation.

use std::collections::BTreeMap;

use crate::{AbstractValue, DType, Primitive, Shape, solve_result_dtype};

/// A validated matrix operation with independently broadcastable leading axes.
///
/// Matrix kernels consume `input_core_shapes`; every result has the common
/// `batch_shape` followed by its corresponding `output_core_avals` shape. An
/// empty `batch_shape.dims` denotes an ordinary, unbatched matrix operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatrixBatchPlan {
    pub batch_shape: Shape,
    pub input_core_shapes: Vec<Shape>,
    pub input_batch_shapes: Vec<Shape>,
    pub output_core_avals: Vec<AbstractValue>,
}

impl MatrixBatchPlan {
    /// Validate the complete operation, including empty batches. Returns `None`
    /// only when `primitive` is not one of the supported matrix operations.
    pub fn for_primitive(
        primitive: Primitive,
        inputs: &[AbstractValue],
        params: &BTreeMap<String, String>,
    ) -> Result<Option<Self>, String> {
        use Primitive::{Cholesky, Det, Eig, Eigh, Lu, Qr, Slogdet, Solve, Svd, TriangularSolve};
        let arity = match primitive {
            Cholesky | Qr | Lu | Svd | Eigh | Det | Slogdet | Eig => 1,
            Solve | TriangularSolve => 2,
            _ => return Ok(None),
        };
        if inputs.len() != arity {
            return Err(format!(
                "{} expects {arity} inputs, got {}",
                primitive.as_str(),
                inputs.len()
            ));
        }
        if inputs.iter().any(|input| input.dtype == DType::Bool) {
            return Err(format!(
                "{} expects numeric matrix operands; boolean inputs are unsupported",
                primitive.as_str()
            ));
        }
        let lhs = &inputs[0];
        let rank = lhs.shape.rank();
        if rank < 2 {
            let actual = if rank == 0 {
                "scalar (rank 0)".to_owned()
            } else {
                format!("rank {rank}")
            };
            return Err(format!(
                "{} expects a matrix of rank >= 2, got {actual}",
                primitive.as_str()
            ));
        }
        let m = lhs.shape.dims[rank - 2];
        let n = lhs.shape.dims[rank - 1];
        if !matches!(primitive, Qr | Lu | Svd) && m != n {
            return Err(format!(
                "{} requires square trailing matrix dimensions, got ({m}, {n})",
                primitive.as_str()
            ));
        }
        let lhs_batch = Shape {
            dims: lhs.shape.dims[..rank - 2].to_vec(),
        };
        let mut plan = Self {
            batch_shape: lhs_batch.clone(),
            input_core_shapes: vec![Shape { dims: vec![m, n] }],
            input_batch_shapes: vec![lhs_batch],
            output_core_avals: Vec::new(),
        };
        let aval = |dtype, dims| AbstractValue {
            dtype,
            shape: Shape { dims },
        };
        let dtype = lhs.dtype;
        let k = m.min(n);
        plan.output_core_avals = match primitive {
            Cholesky => vec![aval(dtype, vec![m, n])],
            Qr => {
                let full = bool_param(params, "full_matrices", false)?;
                let columns = if full { m } else { k };
                vec![aval(dtype, vec![m, columns]), aval(dtype, vec![columns, n])]
            }
            Lu => vec![
                aval(dtype, vec![m, n]),
                aval(DType::I32, vec![k]),
                aval(DType::I32, vec![m]),
            ],
            Svd => {
                let full = bool_param(params, "full_matrices", false)?;
                vec![
                    aval(dtype, vec![m, if full { m } else { k }]),
                    aval(real_dtype(dtype), vec![k]),
                    aval(dtype, vec![if full { n } else { k }, n]),
                ]
            }
            Eigh => vec![aval(real_dtype(dtype), vec![n]), aval(dtype, vec![n, n])],
            Eig => vec![
                aval(DType::Complex128, vec![n]),
                aval(DType::Complex128, vec![n, n]),
            ],
            Det => vec![aval(determinant_dtype(dtype), Vec::new())],
            Slogdet => vec![
                aval(determinant_dtype(dtype), Vec::new()),
                aval(real_dtype(determinant_dtype(dtype)), Vec::new()),
            ],
            Solve => {
                let rhs = &inputs[1];
                // Modern numpy/JAX solve interprets only a rank-one RHS as a
                // vector. Higher-rank RHS values have trailing (n, nrhs) axes.
                let (batch, core, output) = match rhs.shape.dims.as_slice() {
                    [] if n == 1 => (Vec::new(), Vec::new(), vec![1]),
                    [rows] if *rows == n => (Vec::new(), vec![n], vec![n]),
                    dims if dims.len() >= 2 && dims[dims.len() - 2] == n => (
                        dims[..dims.len() - 2].to_vec(),
                        dims[dims.len() - 2..].to_vec(),
                        dims[dims.len() - 2..].to_vec(),
                    ),
                    _ => {
                        return Err(format!(
                            "solve: expected RHS shape [{n}] or [..., {n}, k], got {:?}",
                            rhs.shape.dims
                        ));
                    }
                };
                plan.batch_shape.dims = broadcast_batches(&plan.batch_shape.dims, &batch)?;
                plan.input_batch_shapes.push(Shape { dims: batch });
                plan.input_core_shapes.push(Shape { dims: core });
                vec![aval(solve_result_dtype(dtype, rhs.dtype), output)]
            }
            TriangularSolve => {
                bool_param(params, "lower", true)?;
                bool_param(params, "transpose_a", false)?;
                bool_param(params, "unit_diagonal", false)?;
                let rhs = &inputs[1];
                let batch_rank = plan.batch_shape.rank();
                let rhs_rank = rhs.shape.rank();
                // Keep matching-prefix vectors ahead of matrices when both
                // interpretations are possible. Otherwise a shared matrix
                // such as [n, k] must not be mistaken for a batch of vectors.
                let batched_vector = rhs_rank == batch_rank + 1
                    && rhs.shape.dims.last() == Some(&n)
                    && broadcast_batches(&plan.batch_shape.dims, &rhs.shape.dims[..rhs_rank - 1])
                        .is_ok();
                let (batch, core) = if (rhs_rank == 1 && rhs.shape.dims.first() == Some(&n))
                    || batched_vector
                {
                    (rhs.shape.dims[..rhs_rank - 1].to_vec(), vec![n])
                } else if rhs_rank >= 2 && rhs.shape.dims[rhs_rank - 2] == n {
                    (
                        rhs.shape.dims[..rhs_rank - 2].to_vec(),
                        rhs.shape.dims[rhs_rank - 2..].to_vec(),
                    )
                } else {
                    return Err(format!(
                        "triangular_solve: expected RHS shape [{n}], a matching batch of vectors, or [..., {n}, k], got {:?}",
                        rhs.shape.dims
                    ));
                };
                plan.batch_shape.dims = broadcast_batches(&plan.batch_shape.dims, &batch)?;
                plan.input_batch_shapes.push(Shape { dims: batch });
                plan.input_core_shapes.push(Shape { dims: core.clone() });
                vec![aval(promote_triangular_dtype(dtype, rhs.dtype), core)]
            }
            _ => return Ok(None),
        };
        for shape in inputs
            .iter()
            .map(|input| &input.shape)
            .chain(plan.input_core_shapes.iter())
            .chain(plan.input_batch_shapes.iter())
            .chain(plan.output_core_avals.iter().map(|output| &output.shape))
            .chain(std::iter::once(&plan.batch_shape))
        {
            if shape.element_count().is_none() {
                return Err(format!(
                    "matrix shape exceeds element count range: {:?}",
                    shape.dims
                ));
            }
        }
        for output in plan.output_avals() {
            if output.shape.element_count().is_none() {
                return Err(format!(
                    "matrix result shape exceeds element count range: {:?}",
                    output.shape.dims
                ));
            }
        }
        Ok(Some(plan))
    }

    /// Reattach the broadcast batch shape to every matrix result.
    #[must_use]
    pub fn output_avals(&self) -> Vec<AbstractValue> {
        self.output_core_avals
            .iter()
            .map(|output| {
                let mut shape = self.batch_shape.clone();
                shape.dims.extend_from_slice(&output.shape.dims);
                AbstractValue {
                    dtype: output.dtype,
                    shape,
                }
            })
            .collect()
    }
}

fn bool_param(params: &BTreeMap<String, String>, key: &str, default: bool) -> Result<bool, String> {
    match params.get(key) {
        None => Ok(default),
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" => Ok(true),
            "0" | "false" | "no" => Ok(false),
            _ => Err(format!(
                "invalid matrix parameter {key}={raw:?}: expected a boolean"
            )),
        },
    }
}

fn broadcast_batches(lhs: &[u32], rhs: &[u32]) -> Result<Vec<u32>, String> {
    let rank = lhs.len().max(rhs.len());
    let mut result = vec![1; rank];
    for (axis, dimension) in result.iter_mut().enumerate() {
        let left = axis
            .checked_sub(rank - lhs.len())
            .map_or(1, |index| lhs[index]);
        let right = axis
            .checked_sub(rank - rhs.len())
            .map_or(1, |index| rhs[index]);
        *dimension = if left == right || right == 1 {
            left
        } else if left == 1 {
            right
        } else {
            return Err(format!(
                "matrix batch dimensions are not broadcast-compatible: {lhs:?} and {rhs:?}"
            ));
        };
    }
    Ok(result)
}

fn real_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Complex64 => DType::F32,
        DType::Complex128 => DType::F64,
        other => other,
    }
}

fn determinant_dtype(dtype: DType) -> DType {
    match dtype {
        DType::BF16
        | DType::F16
        | DType::F32
        | DType::F64
        | DType::Complex64
        | DType::Complex128 => dtype,
        _ => DType::F64,
    }
}

// Preserve triangular_solve's existing arithmetic promotion, including integer
// inputs. General solve deliberately uses the inexact solve_result_dtype instead.
fn promote_triangular_dtype(lhs: DType, rhs: DType) -> DType {
    use DType::{BF16, Bool, Complex64, Complex128, F16, F32, F64, I32, I64, U32, U64};
    match (lhs, rhs) {
        (Complex128, _) | (_, Complex128) => Complex128,
        (Complex64, F64 | I64 | U64) | (F64 | I64 | U64, Complex64) => Complex128,
        (Complex64, _) | (_, Complex64) => Complex64,
        (F64, _) | (_, F64) => F64,
        (F32, _) | (_, F32) => F32,
        (BF16, F16) | (F16, BF16) => F32,
        (BF16, BF16) => BF16,
        (F16, F16) => F16,
        (BF16, Bool | I32 | I64 | U32 | U64) | (Bool | I32 | I64 | U32 | U64, BF16) => BF16,
        (F16, Bool | I32 | I64 | U32 | U64) | (Bool | I32 | I64 | U32 | U64, F16) => F16,
        (U64, I32 | I64) | (I32 | I64, U64) => F64,
        (I32, U32) | (U32, I32) | (I64, U32) | (U32, I64) => I64,
        (I64, _) | (_, I64) => I64,
        (I32, _) | (_, I32) => I32,
        (U64, _) | (_, U64) => U64,
        (U32, _) | (_, U32) => U32,
        (Bool, Bool) => Bool,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn aval(dtype: DType, dims: &[u32]) -> AbstractValue {
        AbstractValue {
            dtype,
            shape: Shape {
                dims: dims.to_vec(),
            },
        }
    }

    #[test]
    fn matrix_batch_plan_broadcasts_solve_and_preserves_matrix_rhs() {
        let plan = MatrixBatchPlan::for_primitive(
            Primitive::Solve,
            &[
                aval(DType::F32, &[2, 1, 3, 3]),
                aval(DType::F64, &[4, 3, 2]),
            ],
            &BTreeMap::new(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(plan.batch_shape.dims, vec![2, 4]);
        assert_eq!(plan.input_core_shapes[1].dims, vec![3, 2]);
        assert_eq!(plan.output_avals(), vec![aval(DType::F64, &[2, 4, 3, 2])]);
        assert!(
            MatrixBatchPlan::for_primitive(
                Primitive::Solve,
                &[aval(DType::F64, &[5, 3, 3]), aval(DType::F64, &[5, 3])],
                &BTreeMap::new(),
            )
            .is_err()
        );
    }

    #[test]
    fn matrix_batch_plan_preserves_empty_axes_and_mixed_outputs() {
        let svd = MatrixBatchPlan::for_primitive(
            Primitive::Svd,
            &[aval(DType::Complex64, &[2, 0, 3, 4])],
            &BTreeMap::new(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            svd.output_avals(),
            vec![
                aval(DType::Complex64, &[2, 0, 3, 3]),
                aval(DType::F32, &[2, 0, 3]),
                aval(DType::Complex64, &[2, 0, 3, 4]),
            ]
        );
        let lu = MatrixBatchPlan::for_primitive(
            Primitive::Lu,
            &[aval(DType::F32, &[0, 4, 3])],
            &BTreeMap::new(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            lu.output_avals(),
            vec![
                aval(DType::F32, &[0, 4, 3]),
                aval(DType::I32, &[0, 3]),
                aval(DType::I32, &[0, 4]),
            ]
        );
    }

    #[test]
    fn matrix_batch_plan_broadcasts_triangular_matrix_and_vector_operands() {
        for (lhs, rhs, core, output) in [
            (vec![2, 3, 3], vec![3, 2], vec![3, 2], vec![2, 3, 2]),
            (vec![5, 3, 3], vec![3, 2], vec![3, 2], vec![5, 3, 2]),
            (
                vec![2, 1, 3, 3],
                vec![4, 3, 2],
                vec![3, 2],
                vec![2, 4, 3, 2],
            ),
            (vec![2, 1, 3, 3], vec![1, 4, 3], vec![3], vec![2, 4, 3]),
            (vec![2, 1, 3, 3], vec![3], vec![3], vec![2, 1, 3]),
            // This ambiguous RHS retains the existing vector interpretation.
            (vec![3, 3, 3], vec![3, 3], vec![3], vec![3, 3]),
            (vec![0, 3, 3], vec![3, 2], vec![3, 2], vec![0, 3, 2]),
        ] {
            let plan = MatrixBatchPlan::for_primitive(
                Primitive::TriangularSolve,
                &[aval(DType::F64, &lhs), aval(DType::F32, &rhs)],
                &BTreeMap::new(),
            )
            .unwrap()
            .unwrap();
            assert_eq!(plan.input_core_shapes[1].dims, core);
            assert_eq!(plan.output_avals(), vec![aval(DType::F64, &output)]);
        }
        assert!(
            MatrixBatchPlan::for_primitive(
                Primitive::TriangularSolve,
                &[aval(DType::F64, &[5, 3, 3]), aval(DType::F64, &[2, 3, 2]),],
                &BTreeMap::new(),
            )
            .is_err()
        );
    }

    #[test]
    fn matrix_batch_plan_validates_even_when_no_lane_executes() {
        assert!(
            MatrixBatchPlan::for_primitive(
                Primitive::Cholesky,
                &[aval(DType::Bool, &[0, 2, 2])],
                &BTreeMap::new(),
            )
            .is_err()
        );
        assert!(
            MatrixBatchPlan::for_primitive(
                Primitive::Solve,
                &[aval(DType::F64, &[0, 2, 2]), aval(DType::Bool, &[2])],
                &BTreeMap::new(),
            )
            .is_err()
        );
        assert!(
            MatrixBatchPlan::for_primitive(
                Primitive::Cholesky,
                &[aval(DType::F64, &[0, 2, 3])],
                &BTreeMap::new(),
            )
            .is_err()
        );
        assert!(
            MatrixBatchPlan::for_primitive(
                Primitive::Qr,
                &[aval(DType::F64, &[0, 2, 3])],
                &BTreeMap::from([("full_matrices".to_owned(), "invalid".to_owned())]),
            )
            .is_err()
        );
        let solve = MatrixBatchPlan::for_primitive(
            Primitive::Solve,
            &[aval(DType::F64, &[0, 2, 2]), aval(DType::F64, &[1, 2, 1])],
            &BTreeMap::new(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(solve.output_avals(), vec![aval(DType::F64, &[0, 2, 1])]);
        assert!(
            MatrixBatchPlan::for_primitive(
                Primitive::Solve,
                &[aval(DType::F64, &[0, 2, 2]), aval(DType::F64, &[3, 2, 1])],
                &BTreeMap::new(),
            )
            .is_err()
        );
    }
}
