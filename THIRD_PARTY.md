# Third-party materials

Xepa's [license](LICENSE) and [commercial terms](COMMERCIAL-LICENSE.md) cover Amptimal's code. [NOTICE](NOTICE) contains the dependency notices and license texts for the [native](Cargo.lock) and [Python](python/xepa/Cargo.lock) builds. This inventory includes optional, build and platform dependencies. The Python wheel also contains a CycloneDX software bill of materials.

The macOS build can use system Accelerate and Metal frameworks. Xepa does not bundle those frameworks. NumPy, SciPy and HiGHS are independent tools used for validation. The examples and tests use small models included with the source.

The public reader supports standard MPS and gzip. Convert encoded EMPS inputs before solving. No EMPS decoder or external benchmark datasets are distributed.
