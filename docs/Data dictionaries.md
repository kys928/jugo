# Dictionaries
## Raw dataset dictionary
| Column | Description |
|--------|-------------|
| path   | The file path to the dashboard within the current project directory. |
| filename | The name of the file. Typically providing chart type information. |
| width | Image width in pixels. |
| height | Image height in pixels. |
| category | Text label indicating the compliancy of the dashboard. |
| label | Numerical label indicating the category of the dashboard (0 - non-compliant, 1 - compliant). |
| md5 | Unique hash value used to identify duplicate files. |
| phash| A digital fingerprint of multimedia content, such as an image or video, used to identify similar content |

## OCR evaluation dataset dictionary
| **Column name** | **Description**                                                                                                                  | **Data type** |
| ------- |----------------------------------------------------------------------------------------------------------------------------------|---------------|
| image_path | File path to the cropped title image used as OCR input.                                                                          | string        |
| title_gt | The full ground-truth title text. It represents the correct text that the OCR model is expected to read from the image.          | string        |
| who_gt  | Represents the “Who” component of the title - the company or reporting entity.                                                   | string        |
| what_gt | Represents the “What” component - the main subject of the dashboard.                                                             | string        |
| unit_gt | The measurement unit associated with the title’s data.                                                                           | string        |
| when_gt | Represents the “When” component - the time period.                                                                                              | string        |
| scenario_gt | Represents the “Scenario” component — indicates whether the data refers to actuals, plan, forecast or other scenario variations. | string        |

## Crops data dictionary
| Column       | Type    | Description                                                                                      |
| ------------ | ------- | ------------------------------------------------------------------------------------------------ |
| `split`      | String  | Dataset split the sample belongs to (e.g. train, validation, test).                              |
| `image_path` | String  | File path to the dashboard/title image used in the pipeline.                                     |
| `width`      | Integer | Image width in pixels.                                                                           |
| `height`     | Integer | Image height in pixels.                                                                          |
| `area`       | Integer | Image area in square pixels, typically `width * height`.                                         |
| `file_size`  | Integer | Size of the image file on disk (usually in bytes).                                               |
| `compliance` | Integer | IBCS compliance label, e.g. `1 = compliant`, `0 = non-compliant` (binary classification target). |
