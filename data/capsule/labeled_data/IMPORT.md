# Import into Label Studio

This folder remains in its original YOLO OBB layout. The generated
`label_studio_tasks.json` file references the images in place and imports the
OBB labels as completed Label Studio annotations.

1. From the repository root, start Label Studio with:

   ```powershell
   .\start-label-studio.ps1
   ```

2. Create a project and use `label_config.xml` as its labeling configuration.
   The tag names and class values must remain unchanged.
3. Open the project's Data Manager, select **Import**, and upload
   `label_studio_tasks.json`.

Do not upload the `images` directory separately; each generated task already
references its image through Label Studio's local-file endpoint.

To regenerate the import file from the YOLO OBB source:

```powershell
.\.venv\Scripts\python.exe scripts\convert_yolo_obb_to_label_studio.py `
  data\capsule\labeled_data `
  --output data\capsule\labeled_data\label_studio_tasks.json `
  --image-root-url "/data/local-files/?d=capsule/labeled_data/images"
```
