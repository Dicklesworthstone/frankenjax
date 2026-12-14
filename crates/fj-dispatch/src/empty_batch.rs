//! Abstract execution for a zero-sized vmap axis.
//!
//! Shape inference visits every branch. Values are lazy and may only be
//! materialized for outputs with no mapped dependency. No mapped slice is
//! fabricated, and unselected branches are never evaluated to obtain a value.

use super::{AxisSpec, DispatchError, TransformExecutionError, per_slice_aval};
use fj_core::{Atom, DType, Equation, Jaxpr, Literal, Primitive, Shape, TensorValue, Value, VarId};
use fj_trace::{ShapedArray, infer_equation_output_avals, infer_output_avals_with_arity};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

#[derive(Clone)]
struct EmptyValue {
    aval: ShapedArray,
    batched: bool,
    source: Option<Rc<ValueSource>>,
}

enum ValueSource {
    Known(Value),
    Unavailable(&'static str),
    Primitive {
        computation: Rc<PrimitiveValues>,
        output_index: usize,
    },
    While {
        computation: Rc<WhileValues>,
        output_index: usize,
    },
    Branch {
        primitive: Primitive,
        selector: EmptyValue,
        choices: Vec<EmptyValue>,
    },
}

struct PrimitiveValues {
    primitive: Primitive,
    inputs: Vec<EmptyValue>,
    params: BTreeMap<String, String>,
    sub_jaxprs: Vec<Jaxpr>,
    output_avals: Vec<ShapedArray>,
    values: RefCell<Option<Vec<Value>>>,
}

struct WhileValues {
    condition: Jaxpr,
    body: Jaxpr,
    condition_captures: Vec<EmptyValue>,
    body_captures: Vec<EmptyValue>,
    carries: Vec<EmptyValue>,
    max_iter: usize,
    values: RefCell<Option<Vec<EmptyValue>>>,
}

fn error(detail: impl Into<String>) -> DispatchError {
    TransformExecutionError::TensorBuild(detail.into()).into()
}

impl EmptyValue {
    fn known(value: Value) -> Self {
        Self {
            aval: ShapedArray::from_value(&value),
            batched: false,
            source: Some(Rc::new(ValueSource::Known(value))),
        }
    }

    fn materialize(&self) -> Result<Value, DispatchError> {
        if self.batched {
            return Err(TransformExecutionError::VmapUnmappedOutputMismatch.into());
        }
        let source = self
            .source
            .as_deref()
            .ok_or_else(|| error("empty vmap unbatched output has no value"))?;
        let value = match source {
            ValueSource::Known(value) => value.clone(),
            ValueSource::Unavailable(detail) => return Err(error(*detail)),
            ValueSource::Primitive {
                computation,
                output_index,
            } => computation.output(*output_index)?,
            ValueSource::While {
                computation,
                output_index,
            } => computation.output(*output_index)?,
            ValueSource::Branch {
                primitive,
                selector,
                choices,
            } => {
                let selected =
                    selected_branch(*primitive, &selector.materialize()?, choices.len())?;
                choices
                    .get(selected)
                    .ok_or_else(|| error("empty vmap branch selection is out of bounds"))?
                    .materialize()?
            }
        };
        if ShapedArray::from_value(&value) != self.aval {
            return Err(error(
                "empty vmap unbatched value disagrees with its inferred shape or dtype",
            ));
        }
        Ok(value)
    }
}

impl PrimitiveValues {
    fn output(&self, index: usize) -> Result<Value, DispatchError> {
        if let Some(values) = self.values.borrow().as_ref() {
            return values
                .get(index)
                .cloned()
                .ok_or_else(|| error("empty vmap unbatched output index is out of bounds"));
        }
        let inputs = self
            .inputs
            .iter()
            .map(EmptyValue::materialize)
            .collect::<Result<Vec<_>, _>>()?;
        let values = if !self.sub_jaxprs.is_empty() {
            let invars: Vec<_> = (0..inputs.len()).map(|index| VarId(index as u32)).collect();
            let outvars: Vec<_> = (0..self.output_avals.len())
                .map(|index| VarId((inputs.len() + index) as u32))
                .collect();
            let equation = Equation {
                primitive: self.primitive,
                inputs: invars.iter().copied().map(Atom::Var).collect(),
                outputs: outvars.iter().copied().collect(),
                params: self.params.clone(),
                sub_jaxprs: self.sub_jaxprs.clone(),
                effects: Vec::new(),
            };
            let program = Jaxpr::new(invars, Vec::new(), outvars, vec![equation]);
            fj_interpreters::eval_jaxpr(&program, &inputs)
                .map_err(|err| error(format!("empty vmap unbatched output: {err}")))?
        } else {
            if self.primitive == Primitive::Split && self.output_avals.len() == 1 {
                fj_lax::eval_primitive(self.primitive, &inputs, &self.params)
                    .map(|value| vec![value])
            } else {
                fj_lax::eval_primitive_multi(self.primitive, &inputs, &self.params)
            }
            .map_err(|err| error(format!("empty vmap unbatched output: {err}")))?
        };
        if values.len() != self.output_avals.len() {
            return Err(error("empty vmap unbatched output arity mismatch"));
        }
        if values
            .iter()
            .zip(&self.output_avals)
            .any(|(value, aval)| ShapedArray::from_value(value) != *aval)
        {
            return Err(error(
                "empty vmap unbatched primitive changed its inferred shape or dtype",
            ));
        }
        let value = values
            .get(index)
            .cloned()
            .ok_or_else(|| error("empty vmap unbatched output index is out of bounds"))?;
        *self.values.borrow_mut() = Some(values);
        Ok(value)
    }
}

impl WhileValues {
    fn output(&self, index: usize) -> Result<Value, DispatchError> {
        if let Some(values) = self.values.borrow().as_ref() {
            return values
                .get(index)
                .ok_or_else(|| error("empty vmap while output index is out of bounds"))?
                .materialize();
        }
        let mut carries = self.carries.clone();
        for _ in 0..self.max_iter {
            let condition = infer_jaxpr(&self.condition, &self.condition_captures, &carries)?;
            let predicate = scalar_literal(&condition[0].materialize()?)?;
            let active = match predicate {
                Literal::Bool(value) => value,
                _ => {
                    predicate.as_f64().ok_or_else(|| {
                        error("empty vmap while condition must be boolean or numeric")
                    })? != 0.0
                }
            };
            if !active {
                let output = carries
                    .get(index)
                    .ok_or_else(|| error("empty vmap while output index is out of bounds"))?
                    .materialize()?;
                *self.values.borrow_mut() = Some(carries);
                return Ok(output);
            }

            let next = infer_jaxpr(&self.body, &self.body_captures, &carries)?;
            for (carry, next) in carries.iter_mut().zip(next) {
                if !carry.batched {
                    // Only the shared state is real when there are no lanes.
                    // Resolve it each iteration to avoid retaining an expanding
                    // lazy expression graph. Mapped carries remain abstract,
                    // so their kernels and captured values are never executed.
                    *carry = EmptyValue::known(next.materialize()?);
                }
            }
        }
        Err(error(
            fj_lax::EvalError::MaxIterationsExceeded {
                primitive: Primitive::While,
                max_iterations: self.max_iter,
            }
            .to_string(),
        ))
    }
}

fn scalar_literal(value: &Value) -> Result<Literal, DispatchError> {
    match value {
        Value::Scalar(literal) => Ok(*literal),
        Value::Tensor(tensor) if tensor.shape.rank() == 0 && tensor.elements.len() == 1 => {
            Ok(tensor.elements[0])
        }
        _ => Err(error("empty vmap branch selector must be scalar")),
    }
}

fn selected_branch(
    primitive: Primitive,
    selector: &Value,
    branch_count: usize,
) -> Result<usize, DispatchError> {
    let literal = scalar_literal(selector)?;
    match primitive {
        Primitive::Cond => {
            let predicate = match literal {
                Literal::Bool(value) => value,
                _ => {
                    literal.as_f64().ok_or_else(|| {
                        error("empty vmap cond predicate must be boolean or numeric")
                    })? != 0.0
                }
            };
            Ok(usize::from(!predicate))
        }
        Primitive::Switch => {
            let index = match literal {
                Literal::I32(value) => u64::try_from(value).unwrap_or(0),
                Literal::I64(value) => u64::try_from(value).unwrap_or(0),
                Literal::U32(value) => u64::from(value),
                Literal::U64(value) => value,
                Literal::Bool(value) => u64::from(u8::from(value)),
                _ => return Err(error("empty vmap switch index must be integer")),
            };
            let last = branch_count
                .checked_sub(1)
                .ok_or_else(|| error("empty vmap switch requires at least one branch"))?;
            Ok(usize::try_from(index).unwrap_or(usize::MAX).min(last))
        }
        _ => Err(error(
            "empty vmap cannot select this control-flow primitive",
        )),
    }
}

fn infer_primitive(
    equation: &Equation,
    inputs: Vec<EmptyValue>,
) -> Result<Vec<EmptyValue>, DispatchError> {
    let input_avals: Vec<_> = inputs.iter().map(|input| input.aval.clone()).collect();
    let output_avals = infer_output_avals_with_arity(
        equation.primitive,
        &input_avals,
        &equation.params,
        equation.outputs.len(),
    )
    .map_err(|err| error(format!("empty vmap shape inference: {err}")))?;
    if output_avals.len() != equation.outputs.len() {
        return Err(error(format!(
            "empty vmap {} inferred {} outputs for {} bindings",
            equation.primitive.as_str(),
            output_avals.len(),
            equation.outputs.len(),
        )));
    }
    let batched = inputs.iter().any(|input| input.batched);
    let computation = (!batched).then(|| {
        Rc::new(PrimitiveValues {
            primitive: equation.primitive,
            inputs,
            params: equation.params.clone(),
            sub_jaxprs: Vec::new(),
            output_avals: output_avals.clone(),
            values: RefCell::new(None),
        })
    });
    Ok(output_avals
        .into_iter()
        .enumerate()
        .map(|(output_index, aval)| EmptyValue {
            aval,
            batched,
            source: computation.as_ref().map(|computation| {
                Rc::new(ValueSource::Primitive {
                    computation: Rc::clone(computation),
                    output_index,
                })
            }),
        })
        .collect())
}

fn infer_scan(
    equation: &Equation,
    inputs: &[EmptyValue],
) -> Result<Vec<EmptyValue>, DispatchError> {
    let input_avals = inputs
        .iter()
        .map(|input| input.aval.clone())
        .collect::<Vec<_>>();
    let output_avals = infer_equation_output_avals(equation, &input_avals)
        .map_err(|err| error(format!("empty vmap scan shape inference: {err}")))?;
    let [body] = equation.sub_jaxprs.as_slice() else {
        return Err(error("empty vmap scan requires one body program"));
    };
    let carry_count = body
        .invars
        .len()
        .checked_sub(1)
        .ok_or_else(|| error("empty vmap scan requires a scanned input"))?;
    if let Some(declared) = equation.params.get("num_carry") {
        let declared = declared
            .parse::<usize>()
            .map_err(|_| error("empty vmap scan num_carry must be an integer"))?;
        if declared != carry_count {
            return Err(error(
                "empty vmap scan num_carry disagrees with its body signature",
            ));
        }
    }
    let const_count = body.constvars.len();
    let prefix_len = const_count + carry_count;
    let constants = &inputs[..const_count];
    let original_carries = &inputs[const_count..prefix_len];
    let scanned = &inputs[prefix_len];
    let length = scanned.aval.shape.dims[0] as usize;
    let element = EmptyValue {
        aval: ShapedArray {
            dtype: scanned.aval.dtype,
            shape: Shape {
                dims: scanned.aval.shape.dims[1..].to_vec(),
            },
        },
        batched: scanned.batched,
        source: None,
    };
    let mut carries = original_carries.to_vec();
    let mut mapped_outputs = vec![false; output_avals.len()];
    // A carry can acquire a mapped dependency in a later iteration. Join
    // monotonically until stable, bounded by the carry count rather than the
    // scan length. Even length zero visits the body abstractly to validate it.
    for _ in 0..length.max(1).min(carry_count + 1) {
        let mut arguments = carries.clone();
        arguments.push(element.clone());
        let outputs = infer_jaxpr(body, constants, &arguments)?;
        let mut changed = false;
        for (carry, output) in carries.iter_mut().zip(&outputs) {
            if output.batched && !carry.batched {
                carry.batched = true;
                carry.source = None;
                changed = true;
            }
        }
        for (mapped, output) in mapped_outputs.iter_mut().zip(outputs) {
            *mapped |= output.batched;
        }
        if !changed {
            break;
        }
    }
    for (mapped, carry) in mapped_outputs.iter_mut().zip(&carries) {
        *mapped = carry.batched;
    }
    let all_unmapped = inputs.iter().all(|input| !input.batched);
    let computation = (length > 0 && all_unmapped).then(|| {
        Rc::new(PrimitiveValues {
            primitive: Primitive::Scan,
            inputs: inputs.to_vec(),
            params: equation.params.clone(),
            sub_jaxprs: equation.sub_jaxprs.clone(),
            output_avals: output_avals.clone(),
            values: RefCell::new(None),
        })
    });
    output_avals
        .into_iter()
        .enumerate()
        .map(|(index, aval)| {
            if length == 0 && index < carry_count {
                return Ok(original_carries[index].clone());
            }
            let batched = mapped_outputs[index];
            let source = if batched {
                None
            } else if length == 0 {
                Some(Rc::new(ValueSource::Known(Value::Tensor(
                    TensorValue::new(aval.dtype, aval.shape.clone(), Vec::new())
                        .map_err(|err| error(err.to_string()))?,
                ))))
            } else if let Some(computation) = &computation {
                Some(Rc::new(ValueSource::Primitive {
                    computation: Rc::clone(computation),
                    output_index: index,
                }))
            } else {
                // Do not fabricate a mapped argument to execute a scan merely
                // because one result has no mapped dependency.
                Some(Rc::new(ValueSource::Unavailable(
                    "empty vmap cannot materialize an unbatched scan output with mapped operands",
                )))
            };
            Ok(EmptyValue {
                aval,
                batched,
                source,
            })
        })
        .collect()
}

fn infer_while(
    equation: &Equation,
    inputs: &[EmptyValue],
) -> Result<Vec<EmptyValue>, DispatchError> {
    let input_avals: Vec<_> = inputs.iter().map(|input| input.aval.clone()).collect();
    let output_avals = infer_equation_output_avals(equation, &input_avals)
        .map_err(|err| error(format!("empty vmap while shape inference: {err}")))?;
    let [condition, body] = equation.sub_jaxprs.as_slice() else {
        return Err(error(
            "empty vmap while requires condition and body programs",
        ));
    };
    let max_iter = match equation.params.get("max_iter") {
        Some(raw) => raw
            .parse::<usize>()
            .map_err(|_| error("empty vmap while max_iter must be a nonnegative integer"))?,
        None => 1000,
    };
    let (condition_captures, state) = inputs.split_at(condition.constvars.len());
    let (body_captures, original_carries) = state.split_at(body.constvars.len());
    let mut carries = original_carries.to_vec();

    // A mapped value can reach another carry only on a later iteration.
    // Infer the stable layout without assuming the condition is true or
    // executing a synthetic lane. At most one promotion per carry is needed.
    for _ in 0..=carries.len() {
        let outputs = infer_jaxpr(body, body_captures, &carries)?;
        let mut changed = false;
        for (carry, output) in carries.iter_mut().zip(outputs) {
            if output.batched && !carry.batched {
                carry.batched = true;
                carry.source = None;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let predicates = infer_jaxpr(condition, condition_captures, &carries)?;
    let predicate = &predicates[0];
    if matches!(predicate.aval.dtype, DType::Complex64 | DType::Complex128) {
        return Err(error(
            "empty vmap while condition must be boolean or numeric",
        ));
    }
    if predicate.batched {
        // Lane-dependent termination makes even unchanged carries mapped:
        // each lane needs to retain its value when that lane stops.
        for carry in &mut carries {
            carry.batched = true;
            carry.source = None;
        }
    }

    let computation = carries.iter().any(|carry| !carry.batched).then(|| {
        Rc::new(WhileValues {
            condition: condition.clone(),
            body: body.clone(),
            condition_captures: condition_captures.to_vec(),
            body_captures: body_captures.to_vec(),
            carries: carries.clone(),
            max_iter,
            values: RefCell::new(None),
        })
    });
    Ok(output_avals
        .into_iter()
        .zip(carries)
        .enumerate()
        .map(|(output_index, (aval, carry))| EmptyValue {
            aval,
            batched: carry.batched,
            source: if carry.batched {
                None
            } else {
                computation.as_ref().map(|computation| {
                    Rc::new(ValueSource::While {
                        computation: Rc::clone(computation),
                        output_index,
                    })
                })
            },
        })
        .collect())
}

fn infer_conditional(
    equation: &Equation,
    inputs: &[EmptyValue],
) -> Result<Vec<EmptyValue>, DispatchError> {
    let primitive = equation.primitive;
    let (selector, bindings) = inputs.split_first().ok_or_else(|| {
        error(format!(
            "empty vmap {} requires a selector",
            primitive.as_str()
        ))
    })?;
    if selector.aval.shape.rank() != 0 {
        return Err(error(format!(
            "empty vmap {} selector must be scalar per mapped element",
            primitive.as_str(),
        )));
    }
    match primitive {
        Primitive::Cond => {
            if equation.sub_jaxprs.len() != 2 {
                return Err(error("empty vmap cond requires exactly two branches"));
            }
            if matches!(selector.aval.dtype, DType::Complex64 | DType::Complex128) {
                return Err(error(
                    "empty vmap cond predicate must be boolean or numeric",
                ));
            }
        }
        Primitive::Switch => {
            if !matches!(
                selector.aval.dtype,
                DType::I32 | DType::I64 | DType::U32 | DType::U64 | DType::Bool
            ) {
                return Err(error("empty vmap switch index must be integer"));
            }
            if let Some(raw) = equation.params.get("num_branches") {
                let declared = raw
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| error("empty vmap switch num_branches must be an integer"))?;
                if declared != equation.sub_jaxprs.len() {
                    return Err(error(format!(
                        "empty vmap switch declares {declared} branches but carries {}",
                        equation.sub_jaxprs.len(),
                    )));
                }
            }
        }
        _ => return Err(error("empty vmap cannot infer this control-flow primitive")),
    }

    let branches = equation
        .sub_jaxprs
        .iter()
        .enumerate()
        .map(|(index, branch)| {
            let expected = branch.constvars.len() + branch.invars.len();
            if bindings.len() != expected {
                return Err(error(format!(
                    "empty vmap {} branch {index} expects {expected} capture/argument bindings, got {}",
                    primitive.as_str(),
                    bindings.len(),
                )));
            }
            if branch.outvars.len() != equation.outputs.len() {
                return Err(error(format!(
                    "empty vmap {} branch {index} output arity mismatch: expected {}, got {}",
                    primitive.as_str(),
                    equation.outputs.len(),
                    branch.outvars.len(),
                )));
            }
            let (constants, arguments) = bindings.split_at(branch.constvars.len());
            infer_jaxpr(branch, constants, arguments)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let first = branches
        .first()
        .ok_or_else(|| error("empty vmap conditional requires at least one branch"))?;
    for (branch_index, outputs) in branches.iter().enumerate().skip(1) {
        for (output_index, (expected, output)) in first.iter().zip(outputs).enumerate() {
            if output.aval != expected.aval {
                return Err(error(format!(
                    "empty vmap {} branch {branch_index} output {output_index} shape/dtype mismatch: expected {:?}, got {:?}",
                    primitive.as_str(),
                    expected.aval,
                    output.aval,
                )));
            }
        }
    }

    Ok(first
        .iter()
        .enumerate()
        .map(|(index, first_output)| {
            let choices: Vec<_> = branches
                .iter()
                .map(|outputs| outputs[index].clone())
                .collect();
            // A mapped selector selects per lane. With an unmapped selector,
            // join each output's mapped status across every branch.
            let batched = selector.batched || choices.iter().any(|output| output.batched);
            EmptyValue {
                aval: first_output.aval.clone(),
                batched,
                source: (!batched).then(|| {
                    Rc::new(ValueSource::Branch {
                        primitive,
                        selector: selector.clone(),
                        choices,
                    })
                }),
            }
        })
        .collect())
}

fn infer_jaxpr(
    jaxpr: &Jaxpr,
    constants: &[EmptyValue],
    arguments: &[EmptyValue],
) -> Result<Vec<EmptyValue>, DispatchError> {
    if constants.len() != jaxpr.constvars.len() || arguments.len() != jaxpr.invars.len() {
        return Err(error("empty vmap Jaxpr capture/argument arity mismatch"));
    }
    if !jaxpr.effects.is_empty() || jaxpr.equations.iter().any(|eqn| !eqn.effects.is_empty()) {
        return Err(error("empty vmap does not execute effectful bodies"));
    }
    let mut env: BTreeMap<VarId, EmptyValue> = jaxpr
        .constvars
        .iter()
        .zip(constants)
        .chain(jaxpr.invars.iter().zip(arguments))
        .map(|(var, value)| (*var, value.clone()))
        .collect();
    for equation in &jaxpr.equations {
        let inputs = equation
            .inputs
            .iter()
            .map(|atom| match atom {
                Atom::Var(var) => env.get(var).cloned().ok_or_else(|| {
                    error(format!(
                        "empty vmap references undefined variable v{}",
                        var.0
                    ))
                }),
                Atom::Lit(literal) => Ok(EmptyValue::known(Value::Scalar(*literal))),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let outputs = if equation.sub_jaxprs.is_empty() {
            infer_primitive(equation, inputs)?
        } else if matches!(equation.primitive, Primitive::Cond | Primitive::Switch) {
            infer_conditional(equation, &inputs)?
        } else if equation.primitive == Primitive::Scan {
            infer_scan(equation, &inputs)?
        } else if equation.primitive == Primitive::While {
            infer_while(equation, &inputs)?
        } else {
            return Err(error(format!(
                "empty vmap cannot infer {} with sub-Jaxprs without executing its body",
                equation.primitive.as_str(),
            )));
        };
        if outputs.len() != equation.outputs.len() {
            return Err(error("empty vmap equation output arity mismatch"));
        }
        env.extend(equation.outputs.iter().copied().zip(outputs));
    }
    jaxpr
        .outvars
        .iter()
        .map(|var| {
            env.get(var)
                .cloned()
                .ok_or_else(|| error(format!("empty vmap output v{} is undefined", var.0)))
        })
        .collect()
}

/// Infer a zero-sized mapped result without invoking a mapped kernel. Only
/// genuinely unmapped outputs requested with out_axes=None are materialized.
pub(super) fn execute_empty_vmap(
    jaxpr: &Jaxpr,
    args: &[Value],
    in_axes: &[AxisSpec],
    out_axes: Option<&[AxisSpec]>,
) -> Result<Vec<Value>, DispatchError> {
    if jaxpr.invars.len() != args.len() || !jaxpr.constvars.is_empty() {
        return Err(error(
            "empty vmap requires a closed Jaxpr with matching inputs",
        ));
    }
    if in_axes.len() != args.len() {
        return Err(TransformExecutionError::VmapAxesCountMismatch {
            expected: args.len(),
            actual: in_axes.len(),
        }
        .into());
    }
    if let Some(specs) = out_axes
        && specs.len() != jaxpr.outvars.len()
    {
        return Err(TransformExecutionError::VmapAxesCountMismatch {
            expected: jaxpr.outvars.len(),
            actual: specs.len(),
        }
        .into());
    }
    let inputs = args
        .iter()
        .zip(in_axes)
        .map(|(arg, axis)| {
            let aval = per_slice_aval(arg, axis)
                .ok_or_else(|| error("empty vmap input axis is out of bounds"))?;
            let batched = matches!(axis, AxisSpec::Batched(_));
            Ok(EmptyValue {
                aval,
                batched,
                source: (!batched).then(|| Rc::new(ValueSource::Known(arg.clone()))),
            })
        })
        .collect::<Result<Vec<_>, DispatchError>>()?;
    infer_jaxpr(jaxpr, &[], &inputs)?
        .into_iter()
        .enumerate()
        .map(|(index, output)| {
            let spec = out_axes.map_or(AxisSpec::Batched(0), |specs| specs[index]);
            match spec {
                AxisSpec::NotBatched => output.materialize(),
                AxisSpec::Batched(axis) => {
                    let rank = output.aval.shape.rank() + 1;
                    let resolved = spec
                        .resolve(rank)
                        .filter(|&axis| axis < rank)
                        .ok_or(TransformExecutionError::VmapAxesOutOfBounds { axis, ndim: rank })?;
                    let mut dims = output.aval.shape.dims;
                    dims.insert(resolved, 0);
                    TensorValue::new(output.aval.dtype, Shape { dims }, Vec::new())
                        .map(Value::Tensor)
                        .map_err(|err| error(err.to_string()))
                }
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mixed_while_program() -> Jaxpr {
        let condition = Jaxpr::new(
            vec![VarId(10), VarId(11)],
            vec![VarId(12)],
            vec![VarId(13)],
            vec![equation(
                Primitive::Lt,
                vec![Atom::Var(VarId(11)), Atom::Var(VarId(12))],
                vec![VarId(13)],
            )],
        );
        let mut mapped_kernel = equation(
            Primitive::CustomCall,
            vec![Atom::Var(VarId(16))],
            vec![VarId(18)],
        );
        mapped_kernel.params.insert(
            "target".to_owned(),
            "empty_while_mapped_body_must_not_execute".to_owned(),
        );
        let body = Jaxpr::new(
            vec![VarId(16), VarId(17)],
            vec![VarId(15)],
            vec![VarId(18), VarId(19)],
            vec![
                mapped_kernel,
                equation(
                    Primitive::Add,
                    vec![Atom::Var(VarId(17)), Atom::Var(VarId(15))],
                    vec![VarId(19)],
                ),
            ],
        );
        Jaxpr::new(
            vec![VarId(0), VarId(1), VarId(2), VarId(3)],
            vec![],
            vec![VarId(4), VarId(5)],
            vec![control(
                Primitive::While,
                (0..4).map(|id| Atom::Var(VarId(id))).collect(),
                vec![VarId(4), VarId(5)],
                vec![condition, body],
            )],
        )
    }

    #[test]
    fn empty_while_executes_shared_state_without_fabricating_a_mapped_lane() {
        let program = mixed_while_program();
        let args = vec![
            Value::scalar_i64(3),
            Value::scalar_i64(1),
            empty(DType::F32, &[2, 0, 3]),
            Value::scalar_i64(0),
        ];
        let axes = [
            AxisSpec::NotBatched,
            AxisSpec::NotBatched,
            AxisSpec::Batched(1),
            AxisSpec::NotBatched,
        ];
        let out_axes = [AxisSpec::Batched(-1), AxisSpec::NotBatched];
        let expected = vec![empty(DType::F32, &[2, 3, 0]), Value::scalar_i64(3)];
        assert_eq!(
            execute_empty_vmap(&program, &args, &axes, Some(&out_axes)).unwrap(),
            expected,
        );

        // Exercise the public dispatch route too, including JIT markers on
        // either side of vmap. The mapped CustomCall has no implementation;
        // any attempt to execute even one fabricated lane would fail here.
        for transforms in [
            vec![fj_core::Transform::Vmap],
            vec![fj_core::Transform::Jit, fj_core::Transform::Vmap],
            vec![fj_core::Transform::Vmap, fj_core::Transform::Jit],
        ] {
            let mut ledger = fj_core::TraceTransformLedger::new(program.clone());
            for (index, transform) in transforms.into_iter().enumerate() {
                ledger.push_transform(
                    transform,
                    format!("empty-while-{}-{index}", transform.as_str()),
                );
            }
            let response = crate::dispatch(crate::DispatchRequest {
                mode: fj_core::CompatibilityMode::Strict,
                ledger,
                args: args.clone(),
                backend: "cpu".to_owned(),
                compile_options: BTreeMap::from([
                    ("vmap_in_axes".to_owned(), "none,none,1,none".to_owned()),
                    ("vmap_out_axes".to_owned(), "-1,none".to_owned()),
                ]),
                custom_hook: None,
                unknown_incompatible_features: vec![],
            })
            .unwrap();
            assert_eq!(response.outputs, expected);
            response.composition_proof.verify().unwrap();
        }
    }

    #[test]
    fn empty_while_carry_dependencies_reach_a_fixed_point() {
        // (a, b, c) -> (b, c, mapped_capture). The first carry becomes
        // mapped only after three abstract iterations, even if the concrete
        // loop condition would immediately be false.
        let condition = Jaxpr::new(
            vec![VarId(10), VarId(11), VarId(12)],
            vec![],
            vec![VarId(13)],
            vec![equation(
                Primitive::Copy,
                vec![Atom::Lit(Literal::Bool(false))],
                vec![VarId(13)],
            )],
        );
        let body = Jaxpr::new(
            vec![VarId(20), VarId(21), VarId(22)],
            vec![VarId(23)],
            vec![VarId(21), VarId(22), VarId(23)],
            vec![],
        );
        let program = Jaxpr::new(
            (0..4).map(VarId).collect(),
            vec![],
            vec![VarId(4), VarId(5), VarId(6)],
            vec![control(
                Primitive::While,
                (0..4).map(|id| Atom::Var(VarId(id))).collect(),
                vec![VarId(4), VarId(5), VarId(6)],
                vec![condition, body],
            )],
        );
        let args = [
            empty(DType::I64, &[0]),
            Value::scalar_i64(1),
            Value::scalar_i64(2),
            Value::scalar_i64(3),
        ];
        let axes = [
            AxisSpec::Batched(0),
            AxisSpec::NotBatched,
            AxisSpec::NotBatched,
            AxisSpec::NotBatched,
        ];
        assert_eq!(
            execute_empty_vmap(&program, &args, &axes, None).unwrap(),
            vec![empty(DType::I64, &[0]); 3],
        );
        for index in 0..3 {
            let mut out_axes = [AxisSpec::Batched(0); 3];
            out_axes[index] = AxisSpec::NotBatched;
            assert!(matches!(
                execute_empty_vmap(&program, &args, &axes, Some(&out_axes)),
                Err(DispatchError::TransformExecution(
                    TransformExecutionError::VmapUnmappedOutputMismatch
                )),
            ));
        }
    }

    #[test]
    fn empty_while_mapped_condition_promotes_all_carries() {
        let mut program = mixed_while_program();
        let condition = &mut program.equations[0].sub_jaxprs[0];
        condition.equations[0].primitive = Primitive::Copy;
        condition.equations[0].inputs = vec![Atom::Var(VarId(12))].into_iter().collect();
        let args = [
            empty(DType::Bool, &[0]),
            Value::scalar_i64(1),
            Value::vector_i64(&[4, 5]).unwrap(),
            Value::scalar_i64(0),
        ];
        let axes = [
            AxisSpec::Batched(0),
            AxisSpec::NotBatched,
            AxisSpec::NotBatched,
            AxisSpec::NotBatched,
        ];
        assert_eq!(
            execute_empty_vmap(&program, &args, &axes, None).unwrap(),
            vec![empty(DType::I64, &[0, 2]), empty(DType::I64, &[0])],
        );
        assert!(matches!(
            execute_empty_vmap(
                &program,
                &args,
                &axes,
                Some(&[AxisSpec::Batched(0), AxisSpec::NotBatched]),
            ),
            Err(DispatchError::TransformExecution(
                TransformExecutionError::VmapUnmappedOutputMismatch
            )),
        ));
    }

    #[test]
    fn empty_while_is_lazy_and_enforces_iteration_limits_when_materialized() {
        let mut program = mixed_while_program();
        program.equations[0]
            .params
            .insert("max_iter".to_owned(), "2".to_owned());
        let args = [
            Value::scalar_i64(10),
            Value::scalar_i64(1),
            empty(DType::F64, &[0, 2]),
            Value::scalar_i64(0),
        ];
        let axes = [
            AxisSpec::NotBatched,
            AxisSpec::NotBatched,
            AxisSpec::Batched(0),
            AxisSpec::NotBatched,
        ];
        assert_eq!(
            execute_empty_vmap(&program, &args, &axes, None).unwrap(),
            vec![empty(DType::F64, &[0, 2]), empty(DType::I64, &[0])],
        );
        let failure = execute_empty_vmap(
            &program,
            &args,
            &axes,
            Some(&[AxisSpec::Batched(0), AxisSpec::NotBatched]),
        )
        .unwrap_err();
        assert!(failure.to_string().contains("max iterations"), "{failure}");

        // A false condition leaves the initial unmapped carry available and
        // never reaches the body, including its unregistered mapped kernel.
        let mut already_done = args;
        already_done[3] = Value::scalar_i64(10);
        assert_eq!(
            execute_empty_vmap(
                &program,
                &already_done,
                &axes,
                Some(&[AxisSpec::Batched(0), AxisSpec::NotBatched]),
            )
            .unwrap()[1],
            Value::scalar_i64(10),
        );
    }

    #[test]
    fn empty_while_checks_both_regions_and_iteration_parameters_abstractly() {
        let args = [
            Value::scalar_i64(3),
            Value::scalar_i64(1),
            empty(DType::F32, &[0, 2]),
            Value::scalar_i64(0),
        ];
        let axes = [
            AxisSpec::NotBatched,
            AxisSpec::NotBatched,
            AxisSpec::Batched(0),
            AxisSpec::NotBatched,
        ];
        for mode in 0..6 {
            let mut program = mixed_while_program();
            let loop_equation = &mut program.equations[0];
            let expected = match mode {
                0 => {
                    loop_equation.sub_jaxprs[1].outvars[1] = VarId(16);
                    "preserve carry shapes and dtypes"
                }
                1 => {
                    loop_equation.sub_jaxprs[0].outvars[0] = VarId(10);
                    "condition must return one scalar"
                }
                2 | 3 => {
                    loop_equation.sub_jaxprs[mode - 2]
                        .effects
                        .push("must_not_execute".to_owned());
                    "effectful bodies"
                }
                4 => {
                    loop_equation
                        .params
                        .insert("max_iter".to_owned(), "-1".to_owned());
                    "max_iter"
                }
                _ => {
                    let predicate = &mut loop_equation.sub_jaxprs[0].equations[0];
                    predicate.primitive = Primitive::Copy;
                    predicate.inputs = vec![Atom::Lit(Literal::from_complex64(1.0, 0.0))]
                        .into_iter()
                        .collect();
                    "condition must be boolean or numeric"
                }
            };
            let failure = execute_empty_vmap(&program, &args, &axes, None).unwrap_err();
            assert!(failure.to_string().contains(expected), "{failure}");
        }
    }

    #[test]
    fn scan_mapping_propagates_through_carries_and_preserves_zero_length_carries() {
        // (a, b, x) -> (b, x, a): the first carry becomes mapped only on
        // iteration two, and its emitted values only on iteration three.
        let body = Jaxpr::new(
            vec![VarId(10), VarId(11), VarId(12)],
            vec![],
            vec![VarId(11), VarId(12), VarId(10)],
            vec![],
        );
        let mut scan = control(
            Primitive::Scan,
            vec![
                Atom::Var(VarId(0)),
                Atom::Var(VarId(1)),
                Atom::Var(VarId(2)),
            ],
            vec![VarId(3), VarId(4), VarId(5)],
            vec![body],
        );
        scan.params.insert("num_carry".to_owned(), "2".to_owned());
        let program = Jaxpr::new(
            vec![VarId(0), VarId(1), VarId(2)],
            vec![],
            vec![VarId(3), VarId(4), VarId(5)],
            vec![scan],
        );
        for (length, mapped) in [
            (0, [false, false, false]),
            (1, [false, true, false]),
            (2, [true, true, false]),
            (3, [true, true, true]),
            (100_000, [true, true, true]),
        ] {
            let inputs = [
                EmptyValue::known(Value::scalar_i64(1)),
                EmptyValue::known(Value::scalar_i64(2)),
                EmptyValue {
                    aval: ShapedArray {
                        dtype: DType::I64,
                        shape: Shape::vector(length),
                    },
                    batched: true,
                    source: None,
                },
            ];
            let outputs = infer_jaxpr(&program, &[], &inputs).unwrap();
            assert_eq!(
                outputs
                    .iter()
                    .map(|value| value.batched)
                    .collect::<Vec<_>>(),
                mapped
            );
        }
        let outputs = execute_empty_vmap(
            &program,
            &[
                Value::scalar_i64(1),
                Value::scalar_i64(2),
                empty(DType::I64, &[0, 0]),
            ],
            &[
                AxisSpec::NotBatched,
                AxisSpec::NotBatched,
                AxisSpec::Batched(0),
            ],
            Some(&[
                AxisSpec::NotBatched,
                AxisSpec::NotBatched,
                AxisSpec::Batched(0),
            ]),
        )
        .unwrap();
        assert_eq!(
            outputs,
            vec![
                Value::scalar_i64(1),
                Value::scalar_i64(2),
                empty(DType::I64, &[0, 0])
            ]
        );
    }

    #[test]
    fn unmapped_scan_materializes_captures_and_results_only_when_requested() {
        let body = Jaxpr::new(
            vec![VarId(11), VarId(12)],
            vec![VarId(10)],
            vec![VarId(13), VarId(12)],
            vec![equation(
                Primitive::Add,
                vec![Atom::Var(VarId(11)), Atom::Var(VarId(10))],
                vec![VarId(13)],
            )],
        );
        let scan = control(
            Primitive::Scan,
            vec![
                Atom::Var(VarId(0)),
                Atom::Var(VarId(1)),
                Atom::Var(VarId(2)),
            ],
            vec![VarId(4), VarId(5)],
            vec![body],
        );
        let program = Jaxpr::new(
            vec![VarId(0), VarId(1), VarId(2), VarId(3)],
            vec![],
            vec![VarId(4), VarId(5)],
            vec![scan],
        );
        let inputs = [
            Value::scalar_i64(2),
            Value::scalar_i64(3),
            Value::vector_i64(&[7, 9]).unwrap(),
            empty(DType::I64, &[0]),
        ];
        let axes = [
            AxisSpec::NotBatched,
            AxisSpec::NotBatched,
            AxisSpec::NotBatched,
            AxisSpec::Batched(0),
        ];
        let outputs = execute_empty_vmap(
            &program,
            &inputs,
            &axes,
            Some(&[AxisSpec::NotBatched, AxisSpec::NotBatched]),
        )
        .unwrap();
        assert_eq!(
            outputs,
            vec![Value::scalar_i64(7), Value::vector_i64(&[7, 9]).unwrap()]
        );

        let mut poisoned = program;
        let body = &mut poisoned.equations[0].sub_jaxprs[0];
        body.equations[0].primitive = Primitive::CustomCall;
        body.equations[0].inputs = vec![Atom::Var(VarId(11))].into_iter().collect();
        body.equations[0]
            .params
            .insert("target".to_owned(), "empty_scan_must_stay_lazy".to_owned());
        let outputs = execute_empty_vmap(&poisoned, &inputs, &axes, None).unwrap();
        assert_eq!(
            outputs,
            vec![empty(DType::I64, &[0]), empty(DType::I64, &[0, 2])]
        );
        assert!(
            execute_empty_vmap(
                &poisoned,
                &inputs,
                &axes,
                Some(&[AxisSpec::NotBatched, AxisSpec::NotBatched]),
            )
            .unwrap_err()
            .to_string()
            .contains("custom_call")
        );
    }

    #[test]
    fn empty_scan_rejects_inconsistent_carries_and_effectful_bodies() {
        let body = Jaxpr::new(
            vec![VarId(10), VarId(11)],
            vec![],
            vec![VarId(10), VarId(11)],
            vec![],
        );
        let scan = control(
            Primitive::Scan,
            vec![Atom::Var(VarId(0)), Atom::Var(VarId(1))],
            vec![VarId(2), VarId(3)],
            vec![body],
        );
        let program = Jaxpr::new(
            vec![VarId(0), VarId(1)],
            vec![],
            vec![VarId(2), VarId(3)],
            vec![scan],
        );
        let args = [
            Value::Scalar(Literal::from_f32(1.0)),
            empty(DType::I64, &[0, 0]),
        ];
        let axes = [AxisSpec::NotBatched, AxisSpec::Batched(0)];
        for mode in 0..3 {
            let mut invalid = program.clone();
            let scan = &mut invalid.equations[0];
            let expected = match mode {
                0 => {
                    scan.params.insert("num_carry".to_owned(), "2".to_owned());
                    "num_carry"
                }
                1 => {
                    scan.sub_jaxprs[0].outvars[0] = VarId(11);
                    "carry shapes and dtypes"
                }
                _ => {
                    scan.sub_jaxprs[0]
                        .effects
                        .push("must_not_execute".to_owned());
                    "effectful bodies"
                }
            };
            let failure = execute_empty_vmap(&invalid, &args, &axes, None).unwrap_err();
            assert!(failure.to_string().contains(expected), "{failure}");
        }
    }

    fn equation(primitive: Primitive, inputs: Vec<Atom>, outputs: Vec<VarId>) -> Equation {
        Equation {
            primitive,
            inputs: inputs.into_iter().collect(),
            outputs: outputs.into_iter().collect(),
            params: BTreeMap::new(),
            effects: vec![],
            sub_jaxprs: vec![],
        }
    }

    fn control(
        primitive: Primitive,
        inputs: Vec<Atom>,
        outputs: Vec<VarId>,
        branches: Vec<Jaxpr>,
    ) -> Equation {
        let mut eqn = equation(primitive, inputs, outputs);
        eqn.sub_jaxprs = branches;
        eqn
    }

    fn empty(dtype: DType, dims: &[u32]) -> Value {
        Value::Tensor(
            TensorValue::new(
                dtype,
                Shape {
                    dims: dims.to_vec(),
                },
                vec![],
            )
            .expect("empty tensor"),
        )
    }

    fn constant_branch(primitive: Primitive, lhs: Literal, rhs: Literal) -> Jaxpr {
        Jaxpr::new(
            vec![],
            vec![],
            vec![VarId(10)],
            vec![equation(
                primitive,
                vec![Atom::Lit(lhs), Atom::Lit(rhs)],
                vec![VarId(10)],
            )],
        )
    }

    fn captured_branch(primitive: Primitive) -> Jaxpr {
        Jaxpr::new(
            vec![VarId(11)],
            vec![VarId(10)],
            vec![VarId(12)],
            vec![equation(
                primitive,
                vec![Atom::Var(VarId(10)), Atom::Var(VarId(11))],
                vec![VarId(12)],
            )],
        )
    }

    fn constant_seven() -> Jaxpr {
        constant_branch(Primitive::Add, Literal::I64(3), Literal::I64(4))
    }

    #[test]
    fn empty_cond_with_mapped_predicate_and_capture_preserves_output_axes() {
        let jaxpr = Jaxpr::new(
            vec![VarId(0), VarId(1), VarId(2)],
            vec![],
            vec![VarId(3)],
            vec![control(
                Primitive::Cond,
                vec![
                    Atom::Var(VarId(0)),
                    Atom::Var(VarId(1)),
                    Atom::Var(VarId(2)),
                ],
                vec![VarId(3)],
                vec![
                    captured_branch(Primitive::Add),
                    captured_branch(Primitive::Div),
                ],
            )],
        );
        let outputs = execute_empty_vmap(
            &jaxpr,
            &[
                empty(DType::Bool, &[0]),
                Value::scalar_i64(7),
                empty(DType::I64, &[0, 2]),
            ],
            &[
                AxisSpec::Batched(0),
                AxisSpec::NotBatched,
                AxisSpec::Batched(0),
            ],
            Some(&[AxisSpec::Batched(-1)]),
        )
        .expect("branches infer without a dummy zero divisor");
        assert_eq!(outputs, vec![empty(DType::I64, &[2, 0])]);
    }

    #[test]
    fn empty_cond_materializes_only_selected_needed_unmapped_values() {
        // Shape inference succeeds from the scalar argument. Evaluation
        // requires an FFI registry, which this dispatch does not install.
        let missing = |output| {
            let mut call = equation(
                Primitive::CustomCall,
                vec![Atom::Lit(Literal::I64(1))],
                vec![VarId(output)],
            );
            call.params.insert(
                "target".to_owned(),
                "unregistered_empty_cond_test".to_owned(),
            );
            call
        };
        let jaxpr = Jaxpr::new(
            vec![VarId(0), VarId(1)],
            vec![],
            vec![VarId(0), VarId(2)],
            vec![
                // A dead constant computation must not run just because some
                // unrelated output requests an actual unmapped value.
                missing(90),
                control(
                    Primitive::Cond,
                    vec![Atom::Var(VarId(1))],
                    vec![VarId(2)],
                    vec![
                        constant_seven(),
                        Jaxpr::new(vec![], vec![], vec![VarId(10)], vec![missing(10)]),
                    ],
                ),
            ],
        );
        let axes = [AxisSpec::Batched(0), AxisSpec::NotBatched];
        let outputs = execute_empty_vmap(
            &jaxpr,
            &[empty(DType::I64, &[0]), Value::scalar_bool(true)],
            &axes,
            Some(&axes),
        )
        .expect("unselected and dead custom calls are not evaluated");
        assert_eq!(outputs, vec![empty(DType::I64, &[0]), Value::scalar_i64(7)]);

        let false_args = [empty(DType::I64, &[0]), Value::scalar_bool(false)];
        let err = execute_empty_vmap(&jaxpr, &false_args, &axes, Some(&axes))
            .expect_err("the selected unmapped result needs the missing custom call");
        assert!(err.to_string().contains("custom_call"), "{err}");
        assert_eq!(
            execute_empty_vmap(&jaxpr, &false_args, &axes, None)
                .expect("numeric output axes require shapes only"),
            vec![empty(DType::I64, &[0]), empty(DType::I64, &[0])]
        );
    }

    #[test]
    fn empty_cond_keeps_per_output_mapping_and_computes_captured_constant() {
        let branch = |primitive, offset| {
            Jaxpr::new(
                vec![VarId(11)],
                vec![VarId(10)],
                vec![VarId(12), VarId(13)],
                vec![
                    equation(
                        primitive,
                        vec![Atom::Var(VarId(10)), Atom::Var(VarId(11))],
                        vec![VarId(12)],
                    ),
                    equation(
                        Primitive::Add,
                        vec![Atom::Var(VarId(10)), Atom::Lit(Literal::I64(offset))],
                        vec![VarId(13)],
                    ),
                ],
            )
        };
        let jaxpr = Jaxpr::new(
            vec![VarId(0), VarId(1), VarId(2)],
            vec![],
            vec![VarId(3), VarId(4)],
            vec![control(
                Primitive::Cond,
                vec![
                    Atom::Var(VarId(0)),
                    Atom::Var(VarId(1)),
                    Atom::Var(VarId(2)),
                ],
                vec![VarId(3), VarId(4)],
                vec![branch(Primitive::Add, 1), branch(Primitive::Sub, 2)],
            )],
        );
        let outputs = execute_empty_vmap(
            &jaxpr,
            &[
                Value::scalar_bool(false),
                Value::scalar_i64(5),
                empty(DType::I64, &[0]),
            ],
            &[
                AxisSpec::NotBatched,
                AxisSpec::NotBatched,
                AxisSpec::Batched(0),
            ],
            Some(&[AxisSpec::Batched(0), AxisSpec::NotBatched]),
        )
        .expect("constant capture remains unmapped");
        assert_eq!(outputs, vec![empty(DType::I64, &[0]), Value::scalar_i64(7)]);
    }

    #[test]
    fn empty_cond_unions_mapping_across_unselected_branches() {
        let constant = Jaxpr::new(
            vec![VarId(10)],
            vec![],
            vec![VarId(11)],
            vec![equation(
                Primitive::Copy,
                vec![Atom::Lit(Literal::I64(7))],
                vec![VarId(11)],
            )],
        );
        let identity = Jaxpr::new(vec![VarId(10)], vec![], vec![VarId(10)], vec![]);
        let jaxpr = Jaxpr::new(
            vec![VarId(0), VarId(1)],
            vec![],
            vec![VarId(2)],
            vec![control(
                Primitive::Cond,
                vec![Atom::Var(VarId(0)), Atom::Var(VarId(1))],
                vec![VarId(2)],
                vec![constant, identity],
            )],
        );
        let args = [Value::scalar_bool(true), empty(DType::I64, &[0])];
        let in_axes = [AxisSpec::NotBatched, AxisSpec::Batched(0)];
        assert!(matches!(
            execute_empty_vmap(&jaxpr, &args, &in_axes, Some(&[AxisSpec::NotBatched])),
            Err(DispatchError::TransformExecution(
                TransformExecutionError::VmapUnmappedOutputMismatch
            ))
        ));
        assert_eq!(
            execute_empty_vmap(&jaxpr, &args, &in_axes, None).unwrap(),
            vec![empty(DType::I64, &[0])]
        );
    }

    #[test]
    fn empty_mapped_cond_and_switch_selectors_map_even_equal_constant_outputs() {
        for (primitive, selector) in [
            (Primitive::Cond, empty(DType::Bool, &[0])),
            (Primitive::Switch, empty(DType::I32, &[0])),
        ] {
            let jaxpr = Jaxpr::new(
                vec![VarId(0)],
                vec![],
                vec![VarId(1)],
                vec![control(
                    primitive,
                    vec![Atom::Var(VarId(0))],
                    vec![VarId(1)],
                    vec![constant_seven(), constant_seven()],
                )],
            );
            assert!(matches!(
                execute_empty_vmap(
                    &jaxpr,
                    std::slice::from_ref(&selector),
                    &[AxisSpec::Batched(0)],
                    Some(&[AxisSpec::NotBatched]),
                ),
                Err(DispatchError::TransformExecution(
                    TransformExecutionError::VmapUnmappedOutputMismatch
                ))
            ));
            assert_eq!(
                execute_empty_vmap(&jaxpr, &[selector], &[AxisSpec::Batched(0)], None).unwrap(),
                vec![empty(DType::I64, &[0])]
            );
        }
    }

    #[test]
    fn empty_switch_clamps_indices_and_resolves_nested_captured_branches() {
        let nested = Jaxpr::new(
            vec![VarId(11)],
            vec![VarId(10)],
            vec![VarId(12)],
            vec![control(
                Primitive::Cond,
                vec![
                    Atom::Lit(Literal::Bool(true)),
                    Atom::Var(VarId(10)),
                    Atom::Var(VarId(11)),
                ],
                vec![VarId(12)],
                vec![
                    captured_branch(Primitive::Mul),
                    captured_branch(Primitive::Add),
                ],
            )],
        );
        let mut switch = control(
            Primitive::Switch,
            vec![
                Atom::Var(VarId(1)),
                Atom::Var(VarId(2)),
                Atom::Var(VarId(3)),
            ],
            vec![VarId(4)],
            vec![
                captured_branch(Primitive::Add),
                captured_branch(Primitive::Sub),
                nested,
            ],
        );
        switch
            .params
            .insert("num_branches".to_owned(), "3".to_owned());
        let jaxpr = Jaxpr::new(
            vec![VarId(0), VarId(1), VarId(2), VarId(3)],
            vec![],
            vec![VarId(0), VarId(4)],
            vec![switch],
        );
        for (index, expected) in [
            (Literal::I32(-5), 13),
            (Literal::Bool(false), 13),
            (Literal::I64(1), 7),
            (Literal::I64(2), 30),
            (Literal::I64(99), 30),
            (Literal::U64(u64::MAX), 30),
        ] {
            let outputs = execute_empty_vmap(
                &jaxpr,
                &[
                    empty(DType::I64, &[0]),
                    Value::Scalar(index),
                    Value::scalar_i64(10),
                    Value::scalar_i64(3),
                ],
                &[
                    AxisSpec::Batched(0),
                    AxisSpec::NotBatched,
                    AxisSpec::NotBatched,
                    AxisSpec::NotBatched,
                ],
                Some(&[AxisSpec::Batched(0), AxisSpec::NotBatched]),
            )
            .expect("selected nested branch uses its real captures");
            assert_eq!(
                outputs,
                vec![empty(DType::I64, &[0]), Value::scalar_i64(expected)]
            );
        }
    }

    #[test]
    fn empty_cond_validates_every_branch_shape_dtype_arity_and_capture() {
        let identity = Jaxpr::new(vec![VarId(10)], vec![], vec![VarId(10)], vec![]);
        let constant = |literal| {
            Jaxpr::new(
                vec![VarId(10)],
                vec![],
                vec![VarId(11)],
                vec![equation(
                    Primitive::Copy,
                    vec![Atom::Lit(literal)],
                    vec![VarId(11)],
                )],
            )
        };
        let mut wrong_arity = identity.clone();
        wrong_arity.outvars.push(VarId(10));
        let mut missing_capture = identity.clone();
        missing_capture.constvars.push(VarId(20));
        for (other_branch, operand, expected_error) in [
            (
                constant(Literal::I64(0)),
                empty(DType::I64, &[0, 2]),
                "shape/dtype mismatch",
            ),
            (
                constant(Literal::F32Bits(1.0_f32.to_bits())),
                empty(DType::I64, &[0]),
                "shape/dtype mismatch",
            ),
            (
                wrong_arity,
                empty(DType::I64, &[0]),
                "output arity mismatch",
            ),
            (
                missing_capture,
                empty(DType::I64, &[0]),
                "capture/argument bindings",
            ),
        ] {
            let jaxpr = Jaxpr::new(
                vec![VarId(0), VarId(1)],
                vec![],
                vec![VarId(2)],
                vec![control(
                    Primitive::Cond,
                    vec![Atom::Var(VarId(0)), Atom::Var(VarId(1))],
                    vec![VarId(2)],
                    vec![identity.clone(), other_branch],
                )],
            );
            let err = execute_empty_vmap(
                &jaxpr,
                &[Value::scalar_bool(true), operand],
                &[AxisSpec::NotBatched, AxisSpec::Batched(0)],
                None,
            )
            .expect_err("an unselected invalid branch is still invalid IR");
            assert!(err.to_string().contains(expected_error), "{err}");
        }
    }

    #[test]
    fn empty_conditionals_reject_effects_invalid_selectors_and_branch_counts() {
        for nested_equation_effect in [false, true] {
            let mut effectful = constant_seven();
            if nested_equation_effect {
                effectful.equations[0]
                    .effects
                    .push("test_effect".to_owned());
            } else {
                effectful.effects.push("test_effect".to_owned());
            }
            let jaxpr = Jaxpr::new(
                vec![VarId(0)],
                vec![],
                vec![VarId(1)],
                vec![control(
                    Primitive::Cond,
                    vec![Atom::Lit(Literal::Bool(true))],
                    vec![VarId(1)],
                    vec![constant_seven(), effectful],
                )],
            );
            let err = execute_empty_vmap(
                &jaxpr,
                &[empty(DType::I64, &[0])],
                &[AxisSpec::Batched(0)],
                None,
            )
            .expect_err("unselected effectful branches are rejected");
            assert!(err.to_string().contains("effectful bodies"));
        }

        for (primitive, selector, expected_error) in [
            (
                Primitive::Cond,
                empty(DType::Bool, &[0, 2]),
                "must be scalar",
            ),
            (
                Primitive::Cond,
                empty(DType::Complex64, &[0]),
                "boolean or numeric",
            ),
            (
                Primitive::Switch,
                empty(DType::F32, &[0]),
                "must be integer",
            ),
        ] {
            let jaxpr = Jaxpr::new(
                vec![VarId(0)],
                vec![],
                vec![VarId(1)],
                vec![control(
                    primitive,
                    vec![Atom::Var(VarId(0))],
                    vec![VarId(1)],
                    vec![constant_seven(), constant_seven()],
                )],
            );
            let err = execute_empty_vmap(&jaxpr, &[selector], &[AxisSpec::Batched(0)], None)
                .expect_err("invalid per-slice selector");
            assert!(err.to_string().contains(expected_error), "{err}");
        }

        for declared in ["bad", "3"] {
            let mut switch = control(
                Primitive::Switch,
                vec![Atom::Var(VarId(0))],
                vec![VarId(1)],
                vec![constant_seven(), constant_seven()],
            );
            switch
                .params
                .insert("num_branches".to_owned(), declared.to_owned());
            let jaxpr = Jaxpr::new(vec![VarId(0)], vec![], vec![VarId(1)], vec![switch]);
            assert!(
                execute_empty_vmap(
                    &jaxpr,
                    &[empty(DType::I64, &[0])],
                    &[AxisSpec::Batched(0)],
                    None,
                )
                .is_err()
            );
        }
    }
}
