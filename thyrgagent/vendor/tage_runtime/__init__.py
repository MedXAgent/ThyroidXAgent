"""Self-contained frozen TAge execution runtime.

The legacy modules retain their original top-level import layout because the
TAge planner and executor import ``agents``, ``preprocessing``, ``tools``, and
``config`` dynamically. ``TAgeRuntime`` adds this directory to ``sys.path``
before loading those modules.
"""
