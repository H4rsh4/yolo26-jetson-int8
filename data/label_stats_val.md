# VisDrone2019-DET val: object size after letterboxing

548 images, 38759 boxes (Ultralytics labels: ignored regions dropped).
Image sizes: 1360x765 (408), 960x540 (121), 1920x1080 (19)
COCO-small (area < 32^2 at original resolution): 68.6% of boxes.
Boxes per class: pedestrian 8844, people 5125, bicycle 1287, car 14064, van 1975, truck 750, tricycle 1045, awning-tricycle 532, bus 251, motor 4886

| Input (W x H) | Boxes < 8 px tall | Boxes with shorter side < 8 px | Pedestrian+people < 8 px tall | Median height (px) |
|---|---|---|---|---|
| 640x360 | 24.2% | 45.2% | 22.1% | 12.7 |
| 1024x576 | 7.0% | 22.9% | 5.1% | 20.3 |
| 1280x720 | 4.0% | 14.3% | 2.4% | 25.3 |
| 640x640 | 24.2% | 45.2% | 22.1% | 12.7 |
