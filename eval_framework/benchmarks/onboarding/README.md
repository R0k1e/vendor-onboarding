# Onboarding benchmark layout

`kernel/` contains mechanics that do not name a business domain: queueing, declarative register
expressions, and the local mail transport. A scenario must not add its enums, state, policy, world
generator, oracle, scorer, or report schema to the kernel.

`scenarios/generic_vendor/` owns the complete vendor-onboarding contract. The public benchmark
and adapter name remains `vendor_onboarding`; only its implementation path changed.

## Supported evaluator boundary

Each harness (`claude`, `codex`, `hermes`, `openclaw`) is driven through the
benchmark-neutral `AgentSession` surface; the simulator does not import harness
internals or branch on a harness's native protocol messages.

The live entry point is:

```text
scripts/vendor_onboarding_run.sh
```

with `VENDOR_BACKEND` selecting the harness and `VENDOR_MODEL` a model from
`config/provider.yml` (see the repository README).

A future scenario gets a sibling directory under `scenarios/` and imports only the kernel pieces it
actually shares. It does not branch on industry inside `generic_vendor` and does not reuse vendor
truth or scoring types as cross-domain abstractions.
