//! Abstract execution for a zero-sized vmap axis.
//!
//! Shape inference visits every branch. Values are lazy and may only be
//! materialized for outputs with no mapped dependency. No mapped slice is
//! fabricated, and unselected branches are never evaluated to obtain a value.

use super::{AxisSpec, DispatchError, TransformExecutionError, per_slice_aval};
use fj_core::{Atom, DType, Equation, Jaxpr, Literal, Primitive, Shape, TensorValue, Value, VarId};
use fj_trace::{ShapedArray, infer_output_avals_with_arity};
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
    Primitive {
        computation: Rc<PrimitiveValues>,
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
    output_avals: Vec<ShapedArray>,
    values: RefCell<Option<Vec<Value>>>,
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
            ValueSource::Primitive {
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
        let values = if self.primitive == Primitive::Split && self.output_avals.len() == 1 {
            fj_lax::eval_primitive(self.primitive, &inputs, &self.params).map(|value| vec![value])
        } else {
            fj_lax::eval_primitive_multi(self.primitive, &inputs, &self.params)
        }
        .map_err(|err| error(format!("empty vmap unbatched output: {err}")))?;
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
