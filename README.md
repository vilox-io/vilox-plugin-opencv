# Vilox OpenCV

An offline vision.template v1 provider. Matching uses OpenCV TM_CCOEFF_NORMED, optional alpha masks, scales and non-maximum suppression. Results use full-image pixel coordinates. The minimum score defaults to 0.7, IoU threshold to 0.3 and maximum results to 10.

Use a relocatable Python runtime and a matching private site directory. The Darwin arm64 lock file targets CPython 3.9. Other ABI combinations require a separate dependency lock. Each ZIP carries the runtime and dependencies.

```sh
python3 sdk/plugin/python/package.py ../vilox-plugin-opencv ./out --site ./locked-site --runtime ./python-runtime
```

Run this command from a Vilox checkout. Install the resulting ZIP into a workspace, then select vilox-opencv for vision.template. For catalog publication pass --url with the HTTPS location of the identical ZIP and copy the generated plugins/vilox-opencv directory into the catalog.
