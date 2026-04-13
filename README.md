# 2026_Muheki_et_al
# From Paper to Proof: Revealing Congo Basin Warming Through Rescued Climate Archives

Here we present scripts used to transcribe over 9,000 images of historical weather data from  lnstitut National pour l’Etude et la Recherche
Agronomiques (INERA) using [MeteoSaver](https://github.com/VUB-HYDR/MeteoSaver), our open-source machine-learning based transcription software.


Below is the description of the repository:


## Scripts

```
├── main.py                                             <- Main script to run all the modules 1-6 of MeteoSaver (scripts)
|                                                          i.e. in order (i) configuration, (iI) image-preprocessing module, (iii) table and cell
|                                                          detection model, (iv) transcription, (v) quality assessment and control,
|                                                          and (vi) data formatting and upload
│
├── image_preprocessing_module.py                       <- Script to carry out image preprocessing of the original scans
|                                                          of climate data records
│
├── table_and_cell_detection_model.py                   <- Script to detect the table and cells from the already
|                                                          pre-processed images
│
├── transcription.py                                    <- Script to detect the text within the detected cells using
|                                                          an Optical Character Recognition (OCR) or Handwritten Text
|                                                          Recognition (HTR) model of your choice.
│
├── quality_assessment_and_quality_control.py           <- Script to perform QA/QC checks on the original automatically transcribed data
|                                       
├── validation.py                                       <- Script to generates a visual comparison of daily maximum, minimum,
|                                                          and average temperatures between manually transcribed data and
|                                                          QA/QC checked transcribed data for a specific station
├── observations_vs_simulations.py                      <- Script to generates comparison of trends in daily maximum, minimum,
|                                                          and average temperatures between the INERA observations and
|                                                          ERA5-Land Reanalysis
├── data_formatting_and_upload.py                       <- Script to select the confirmed data (from the QA/QC) and convert it both an excel file 
|                                                          and to the Station Exchange Format, as well plot timeseries per station
├── logger_setup.py                                     <- Script to track the progress of a run
|
└── configuration.ini                                   <- Module 1: Configuration. User-defined settings to ensure smooth running of MeteoSaver

```

## Note
For access to the images (INERA records) contact the authors of this [paper](https://egusphere.copernicus.org/preprints/2025/egusphere-2024-3779/).
The output dataset is available publicly on Zenodo [here](https://zenodo.org/records/18770063).
