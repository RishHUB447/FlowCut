"""Local API package for FlowCut.

Run it with `flowcut serve`, or point uvicorn at `flowcut.api.app:app`.

`app` is deliberately not re-exported here: doing so shadows the `flowcut.api.app`
submodule for `import flowcut.api.app as ...`.
"""
