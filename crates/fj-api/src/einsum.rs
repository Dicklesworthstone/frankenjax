//! Einstein summation lowered to traceable array primitives.

use fj_core::{DType, Primitive};
use fj_lax::einsum::EinsumSpec;
use fj_trace::{TraceError, TracerRef};

fn invalid(detail: impl Into<String>) -> TraceError {
    TraceError::ShapeInferenceFailed {
        primitive: Primitive::DotGeneral,
        detail: detail.into(),
    }
}

/// Trace a one- or two-operand Einstein summation, for example
/// `einsum("...ij,...jk->...ik", inputs)` inside a `jit_fn` closure.
/// Repeated subscripts select a diagonal, missing output subscripts are
/// summed, and ellipses broadcast across the leading batch dimensions.
pub fn einsum(subscripts: &str, operands: &[TracerRef]) -> Result<TracerRef, TraceError> {
    let shapes: Vec<Vec<usize>> = operands
        .iter()
        .map(|x| x.aval().shape.dims.iter().map(|&d| d as usize).collect())
        .collect();
    let shapes: Vec<_> = shapes.iter().map(Vec::as_slice).collect();
    let spec = EinsumSpec::parse(subscripts, &shapes).map_err(|err| invalid(err.to_string()))?;
    let dtype = match operands {
        [x] => x.aval().dtype,
        [a, b] => fj_lax::promote_dtype_public(a.aval().dtype, b.aval().dtype),
        _ => return Err(invalid("einsum requires one or two operands")),
    };

    let mut prepared = Vec::with_capacity(operands.len());
    for (operand, input) in operands.iter().zip(&spec.inputs) {
        let mut value = operand.clone();
        if value.aval().dtype != dtype {
            value = value.convert_element_type(dtype)?;
        }
        let mut labels: Vec<char> = input.chars().collect();
        while let Some((j, i)) = labels.iter().enumerate().find_map(|(j, label)| {
            labels[..j].iter().position(|previous| previous == label).map(|i| (j, i))
        }) {
            let label = labels[i];
            let others: Vec<_> = (0..labels.len()).filter(|&axis| axis != i && axis != j).collect();
            let n = value.aval().shape.dims[i];
            let mut shape: Vec<_> = others.iter().map(|&axis| value.aval().shape.dims[axis]).collect();
            let mut remaining: Vec<_> = others.iter().map(|&axis| labels[axis]).collect();
            remaining.push(label);

            // Move the repeated axes to the end. In each contiguous n-by-n
            // block, diagonal entries occur at flat offsets 0, n+1, 2(n+1), ...
            if n <= 1 || shape.contains(&0) {
                shape.push(n);
                // For a singleton diagonal, keep the order of other axes when
                // dropping the two singleton axes and appending the new one.
                value = value.reshape(&shape)?;
            } else {
                let mut order = others;
                order.extend([i, j]);
                value = permute(&value, &order)?;
                let square = n.checked_mul(n).ok_or_else(|| invalid("einsum diagonal exceeds the u32 flattened dimension"))?;
                shape.push(square);
                value = value.reshape(&shape)?;
                let mut strides = vec![1; shape.len()];
                strides[remaining.len() - 1] = n + 1;
                value = value.slice(&vec![0; shape.len()], &shape, Some(&strides))?;
            }
            labels = remaining;
        }
        let extents: Vec<_> = labels.iter().map(|label| spec.dimensions[label] as u32).collect();
        if extents != value.aval().shape.dims {
            value = value.broadcast_in_dim(&extents, &(0..extents.len()).collect::<Vec<_>>())?;
        }
        prepared.push((value, labels));
    }

    let output: Vec<_> = spec.output.chars().collect();
    // A label that occurs in one operand only can be summed before the dot.
    // This avoids constructing the full outer product just to reduce it.
    for i in 0..prepared.len() {
        let axes: Vec<i64> = prepared[i].1.iter().enumerate().filter_map(|(axis, label)| {
            (!output.contains(label) && !prepared.iter().enumerate().any(|(j, (_, other))| j != i && other.contains(label)))
                .then_some(axis as i64)
        }).collect();
        if !axes.is_empty() {
            let (value, labels) = &mut prepared[i];
            *value = if dtype == DType::Bool {
                value.reduce_or(Some(&axes))?
            } else {
                value.reduce_sum(Some(&axes))?
            };
            *labels = labels.iter().enumerate().filter_map(|(axis, &label)| (!axes.contains(&(axis as i64))).then_some(label)).collect();
        }
    }

    let (value, labels) = match prepared.as_slice() {
        [(x, labels)] => (x.clone(), labels.clone()),
        [(a, left), (b, right)] => {
            let mut lc = Vec::new();
            let mut rc = Vec::new();
            let mut lb = Vec::new();
            let mut rb = Vec::new();
            let mut labels = Vec::new();
            for (l, &label) in left.iter().enumerate() {
                if let Some(r) = right.iter().position(|&v| v == label) {
                    if output.contains(&label) {
                        lb.push(l);
                        rb.push(r);
                        labels.push(label);
                    } else {
                        lc.push(l);
                        rc.push(r);
                    }
                }
            }
            // dot_general returns batch axes followed by lhs and rhs free axes.
            labels.extend(left.iter().copied().filter(|l| !right.contains(l)));
            labels.extend(right.iter().copied().filter(|r| !left.contains(r)));
            (a.dot_general(b, &lc, &rc, &lb, &rb)?, labels)
        }
        _ => return Err(invalid("einsum requires one or two operands")),
    };
    let order = output.iter().map(|label| {
        labels.iter().position(|v| v == label).ok_or_else(|| invalid("missing einsum output label"))
    }).collect::<Result<Vec<_>, _>>()?;
    permute(&value, &order)
}

fn permute(x: &TracerRef, order: &[usize]) -> Result<TracerRef, TraceError> {
    if order.iter().copied().eq(0..order.len()) {
        Ok(x.clone())
    } else {
        x.transpose(Some(order))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{grad_fn, jit_fn};
    use fj_core::{Shape, TensorValue, Value};

    fn tensor(shape: &[u32], data: &[f64]) -> Value {
        Value::Tensor(TensorValue::new_f64_values(Shape { dims: shape.to_vec() }, data.to_vec()).unwrap())
    }

    #[test]
    fn jit_einsum_broadcasts_batches_and_reorders_output() {
        let a = tensor(&[1, 2, 2], &[1., 2., 3., 4.]);
        let b = tensor(&[2, 2, 1], &[5., 6., 7., 8.]);
        let out = jit_fn(|xs| Ok(vec![einsum("...ik,...kj->j...i", xs)?]), vec![a, b]).unwrap();
        assert_eq!(out, vec![tensor(&[1, 2, 2], &[17., 39., 23., 53.])]);
    }

    #[test]
    fn einsum_diagonal_and_dot_gradient() {
        let a = tensor(&[2, 2], &[1., 11., 13., 3.]);
        let weights = tensor(&[2], &[2., 5.]);
        let args = vec![a, weights];
        let output = jit_fn(|xs| Ok(vec![einsum("ii,i->", xs)?]), args.clone()).unwrap();
        assert_eq!(output, vec![Value::scalar_f64(17.)]);
        let gradient = grad_fn(|xs| Ok(vec![einsum("ii,i->", xs)?]), args).unwrap();
        assert_eq!(gradient[0], tensor(&[2, 2], &[2., 0., 0., 5.]));
    }

    #[test]
    fn einsum_promotes_boolean_before_unilateral_reduction() {
        let a = Value::Tensor(TensorValue::new(DType::Bool, Shape { dims: vec![3, 2] },
            [true, false, true, true, false, false].map(fj_core::Literal::Bool).to_vec()).unwrap());
        let weights = tensor(&[2], &[2., 5.]);
        let out = jit_fn(|xs| Ok(vec![einsum("ij,j->j", xs)?]), vec![a, weights]).unwrap();
        assert_eq!(out, vec![tensor(&[2], &[4., 5.])]);
    }
}
