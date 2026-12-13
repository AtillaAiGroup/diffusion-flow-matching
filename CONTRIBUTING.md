# Contributing

Issues and pull requests are welcome. Ground rules:

- Keep the zero-dependency constraint (Python standard library only).
- New samplers/models need a test and, where quality is claimed, a
  measured number from `python -m diffusion_flow_matching benchmark`.
- Run `python -m unittest discover -s tests -v` before submitting.

By AtillAI — https://atillai.ir
