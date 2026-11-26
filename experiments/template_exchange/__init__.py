"""Template exchange between the SMU-HMC and KMVE report libraries (Supplementary Table "template exchange").

The reports are regenerated from the same tool outputs after exchanging the clause templates; the report format of each
test set stays the same.

- SMU-HMC and ZJH-TS with KMVE templates: the gland and nodule sentences come from the KMVE library
  (``report_profiles/KMVE``, filled with the measured nodule sizes); the measurement sentence, the lymph-node sentence
  and the impression of the original report are kept.
- KMVE with SMU-HMC templates: the report is generated with the SMU-HMC library (``report_profiles/default``); only the
  gland, nodule and lymph-node sentences are kept (no measurement sentence, no impression), and nodule sizes are
  written as ``_2DS_``, as in KMVE reports.

``generate.py`` writes these reports (``template-exchange-generate``); ``paper_table.py`` reproduces the table from the
paper data package (``paper-template-exchange``).
"""
