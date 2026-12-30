# Vilox OpenCV

An offline vision.template v1 provider. Matching uses OpenCV TM_CCOEFF_NORMED, optional alpha masks, scales and non-maximum suppression. Results use full-image pixel coordinates. A constant search region returns no matches. For a single result, the provider selects the maximum response per scale before comparing scales. The minimum score defaults to 0.7, IoU threshold to 0.3 and maximum results to 10.

Use a relocatable Python runtime and a matching private site directory. The 0.1.2 Darwin arm64 build uses requirements-darwin-arm64-cp312.txt and CPython 3.12. Other ABI combinations require a separate dependency lock. Each ZIP carries the runtime and dependencies.

```sh
python3 sdk/plugin/python/package.py ../vilox-plugin-opencv ./out --site ./locked-site --runtime ./python-runtime
```

Run this command from a Vilox checkout. Install the resulting ZIP into a workspace, then select vilox-opencv for vision.template. For catalog publication pass --url with the HTTPS location of the identical ZIP and copy the generated plugins/vilox-opencv directory into the catalog.

Positive intersection-over-union values at or above the configured threshold
suppress lower-ranked matches. Disjoint matches are retained at zero.

Run `python3 verify.py /path/to/installed/launch` with the locked dependencies
to check the packaged action against generated images. The checks cover
coordinates, confidence, region clipping, transparent masks, multiple scales,
suppression boundaries, blank screens and malformed options.
