"""Template-bank builder (experimental).

Builds a report-template profile from a user's corpus of Chinese thyroid ultrasound reports with the
procedure used for the SMU-HMC template library, so that the profile can be used by the default
report generator without code changes. The original SMU-HMC build scripts are kept in ``legacy/``;
only constants that differ between corpora were lifted to module level (see ``legacy/README.md``).

Entry points:
- ``python -m thyrgagent.template_builder build ...`` (command line, used by the web import as well);
- ``python -m thyrgagent.template_builder validate|selftest ...`` (check a built profile; robustness suite);
- ``thyrgagent.template_builder.pipeline.build(...)`` (Python).

Built profiles are discovered by ``thyrgagent.report_profiles`` from the user profile directory and
are marked as experimental. See ``skills/template-bank-builder/SKILL.md``.
"""

BUILDER_VERSION = "0.3.0-experimental"
