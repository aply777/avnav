## Summary

<!-- What changed, in one or two sentences. -->

## Affected modules

<!-- Which workstream and which files. -->

## Known limitations or risks

<!-- Anything the reviewer should not assume is handled. -->

## Checklist

- [ ] `python tools/run_ci_checks.py` passes: CI's lint, format, tests and docs build, which GitHub does not run on fork pull requests in this private repository
- [ ] Tests and docstrings updated in this same PR
- [ ] `pytest` passes locally
- [ ] `ruff check .` and `ruff format --check .` pass locally
- [ ] If this can move the car: `python tools/bend_acceptance.py run` passes in Webots, and its verdict is pasted above
- [ ] AI assistance declared in the commit message where AI materially contributed
- [ ] I can explain every line of this change in the Q&A
