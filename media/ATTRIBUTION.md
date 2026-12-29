# Sources and licences

| Files | Source | Licence |
|---|---|---|
| `clip.mp4`, and the pictures in `recorded/` | first 20 s of ["Pedestrian area Ljubljana"](https://commons.wikimedia.org/wiki/File:Pedestrian_area_Ljubljana.webm), Wikimedia Commons, scaled to 1280 × 720. The board server replays it instead of a camera | CC BY 3.0 |
| `calib/`, `val/`, `test/` (pictures) | the 128 pictures of COCO128, in order: 32 for calibration, 64 for validation, 32 for the test | from [COCO](https://cocodataset.org/#termsofuse); the photos belong to their authors on Flickr |
| `val/`, `test/` (labels) | Ultralytics COCO128 | as delivered with the download: `COCO128_LICENSE.txt` |
| `images/bus.jpg`, `images/zidane.jpg` | Ultralytics repository | AGPL-3.0 |
| `../models/` | YOLOv8n and YOLOv8s by [Ultralytics](https://github.com/ultralytics/ultralytics), exported and compiled by us | AGPL-3.0 |
| `live_backup.mp4` | our live view running on ["Staff in a maternity hospital"](https://mixkit.co/free-stock-video/staff-in-a-maternity-hospital-24876/), Mixkit | [Mixkit Restricted License](https://mixkit.co/license/modal/videoRestricted/): educational and other non-commercial projects. **Remove it if you charge for the workshop** |
| `ceiling/meeting*`, `ceiling/door.jpg`, `ceiling/lights_off.jpg`, `ceiling/dataset/` | [HABBOF](https://vip.bu.edu/projects/vsns/cossy/datasets/habbof/), Boston University: single pictures, made smaller, with the labels of the dataset. S. Li, M. O. Tezcan, P. Ishwar, J. Konrad, "Supervised People Counting Using An Overhead Fisheye Camera", IEEE AVSS, Sep. 2019. The identities of the people in `meeting_clip.json` and the detections in it are ours | [ODbL 1.0](http://opendatacommons.org/licenses/odbl/1.0/) with [DbCL 1.0](http://opendatacommons.org/licenses/dbcl/1.0/) on the download page, and "for non-commercial purposes" on the main page and in the README. **Ask the authors before you charge for the workshop** |
| `ceiling/exhibition.jpg`, `ceiling/street.jpg` | [WEPDTOF](https://vip.bu.edu/projects/vsns/cossy/datasets/wepdtof/), Boston University: one picture each, made smaller. M. O. Tezcan, Z. Duan, M. Cokbas, P. Ishwar, J. Konrad, "WEPDTOF: A Dataset and Benchmark Algorithms for In-the-Wild People Detection and Tracking from Overhead Fisheye Cameras", WACV 2022 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), "for non-commercial research use only" ([download page](https://vip.bu.edu/projects/vsns/cossy/datasets/wepdtof/download/)). Ask the authors before you charge |
| `ceiling/yolo_tasks.jpg` | YOLOv8n models on a picture from HABBOF, and on `boats.jpg` from Ultralytics | AGPL-3.0, and HABBOF as above |
| `recorded/`, `milestones.json` | our own measurements on the board | |

`hospital.mp4` is the original of that Mixkit clip and is not in the repository. Only the live view of the board needs it (`board.watch("backup")`):
download the 720p version from the page above, save it as `media/hospital.mp4`, and run `board/deploy.sh` again.
