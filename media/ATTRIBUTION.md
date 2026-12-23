# Sources and licences

| Files | Source | Licence |
|---|---|---|
| `clip.mp4`, and the pictures in `recorded/` | first 20 s of ["Pedestrian area Ljubljana"](https://commons.wikimedia.org/wiki/File:Pedestrian_area_Ljubljana.webm), Wikimedia Commons, scaled to 1280 × 720. The board server replays it instead of a camera | CC BY 3.0 |
| `calib/`, `val/`, `test/` (pictures) | the 128 pictures of COCO128, in order: 32 for calibration, 64 for validation, 32 for the test | from [COCO](https://cocodataset.org/#termsofuse); the photos belong to their authors on Flickr |
| `val/`, `test/` (labels) | Ultralytics COCO128 | as delivered with the download: `COCO128_LICENSE.txt` |
| `images/bus.jpg`, `images/zidane.jpg` | Ultralytics repository | AGPL-3.0 |
| `../models/` | YOLOv8n and YOLOv8s by [Ultralytics](https://github.com/ultralytics/ultralytics), exported and compiled by us | AGPL-3.0 |
| `live_backup.mp4` | our live view running on ["Staff in a maternity hospital"](https://mixkit.co/free-stock-video/staff-in-a-maternity-hospital-24876/), Mixkit | [Mixkit Restricted License](https://mixkit.co/license/modal/videoRestricted/): educational and other non-commercial projects. **Remove it if you charge for the workshop** |
| `recorded/`, `milestones.json` | our own measurements on the board | |

`hospital.mp4` is the original of that Mixkit clip and is not in the repository. Only the live view of the board needs it (`board.watch("backup")`):
download the 720p version from the page above, save it as `media/hospital.mp4`, and run `board/deploy.sh` again.
