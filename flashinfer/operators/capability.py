"""Derived capability bindings for schema-based direct operator interfaces."""

from flashinfer.runtime import Backend, KernelCapabilityBinding, SchemaError
from flashinfer.jit.core import _canonical_hash


def direct_operator_binding(operator, capability, backend, kernel_id):
    if capability.op != operator.op:
        raise SchemaError("direct capability binding requires the operator's capability")
    if operator.torch_declarations is not None:
        # Handwritten facades can mutate inputs. Bind the same functional/out
        # schemas and write aliases that will be registered with Torch.
        declarations = tuple(operator.torch_declarations())
        name = "flashinfer::" + operator.name
        names = tuple(d.name for d in declarations)
        functional = {name, *(name + "_" + variant for variant in operator.torch_variants)}
        allowed = functional | {item + "_out" for item in functional}
        if len(set(names)) != len(names) or not functional <= set(names) or set(names) - allowed:
            raise SchemaError("custom Torch declarations must identify the direct operator")
        schema = [(d.name, d.schema, d.mutates_args) for d in declarations]
    elif operator.schema and operator.public_entry is None:
        schema = operator.schema
    else:
        raise SchemaError("direct capability binding requires an exported operator schema")
    return KernelCapabilityBinding(
        domain="operator", profile_id=operator.op, rule_id=kernel_id,
        profile_fingerprint=_canonical_hash(dict(
            schema=schema, outputs=operator.output_names,
            backend=Backend(backend).value, capability=capability.to_dict(),
        )),
    )


def validate_direct_operator_binding(descriptor):
    """Keep direct Tensor/ACLNN contracts distinct from AttentionPlan POD ABIs."""
    from .catalog import definition

    binding = descriptor.capability_binding
    if binding is None or binding.domain != "operator":
        raise SchemaError("direct operator requires its capability binding")
    operator = definition(descriptor.op)
    expected = direct_operator_binding(operator, descriptor.capability,
                                       descriptor.backend, descriptor.kernel_id)
    if binding != expected:
        raise SchemaError("direct operator capability/schema binding mismatch")
    if descriptor.backend == Backend.ASCENDC:
        abi = descriptor.launch_abi
        if (abi is None or not abi.abi_name.startswith("aclnn.")
                or abi.argument_names != ("workspace", "workspace_bytes", "executor", "stream")):
            raise SchemaError("direct Ascend C operator requires its ACLNN launch ABI")
