"""Model definitions, one module per model family.

* ``image_adaptive`` - ``ImageAdaptiveCNN`` image-filter front end (needs only torch).
* ``ia_yolo`` - IA-YOLO detector, validator and trainer (needs ultralytics).
* ``rtdetr`` - RT-DETRv2 (ViT) baseline loader (needs transformers at call time).

Import from the submodules directly to avoid loading unneeded dependencies.
"""
