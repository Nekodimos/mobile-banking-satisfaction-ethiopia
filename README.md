# Impact of Mobile Banking Payment Usability and Speed on Customer Satisfaction in Ethiopia

## Project Description
This study investigates how mobile banking payment usability and payment speed affect customer satisfaction in Ethiopia, focusing on **telebirr**, **Commercial Bank of Ethiopia (CBE)**, and **Bank of Abyssinia (BoA)**. Survey data were collected from 41 active users (26 Addis Ababa University students and 15 shopkeepers/merchants around 4-Kilo) using a bilingual (Amharic and English) 5-point Likert questionnaire and analyzed using descriptive statistics, Pearson correlation, and multiple linear regression.

*Course: Information Systems Research and Writing — Addis Ababa University (December 2026)*

## Group Members and Roles
| Name | ID | Role |
| :--- | :--- | :--- |
| Abrham Mehari | UGR/7169/17 | Literature Review, 4 Kilo Data Collection & Final Report Drafting |
| Adonay Teferi | UGR/0128/17 | Instrument Design, Amharic Translation & Pilot Testing |
| Dawit Tekeba | UGR/2102/17 | Google Form Setup, Student Data Collection, Amharic Translation & Pilot Testing  |
| Eyosiyas Daniel | UGR/6106/17 | Reference Verification, 4-Kilo Data Collection & Report Editing |
| Nekodimos Million | UGR/1428/17 | Repository Management, Report Editing & Presentation Slides |

*(Adjust any role above if your teammates handled different tasks!)*

## Repository Structure
- `proposal/` – Initial research proposal and updated research design notes
- `instruments/` – Pilot survey draft (`pilot-survey.md`) and final 11-item bilingual survey (`final-survey.md`)
- `pilot-study/` – Pilot testing observations (n = 11) and survey revision notes
- `data/` – Raw Google Forms export (`raw_responses.csv`) and cleaned, anonymized dataset (`cleaned_survey_data.csv`, N = 41)
- `analysis/` – Python analysis script (`analysis.py`), statistical summary (`results_summary.txt`), and generated charts (`.png`)
- `report/` – Final research report PDF, Group Contribution Statement, and AI Usage Declaration
- `presentation/` – Final presentation slides
- `meeting-notes/` – Chronological logs of group meetings and decisions
- `references/` – APA 7th edition bibliography

## Software and Datasets Used
- **Data Collection:** Google Forms (bilingual Amharic & English)
- **Dataset:** `data/cleaned_survey_data.csv` (41 anonymized survey responses across telebirr, CBE, and BoA)
- **Analysis & Visualization:** Python 3 (`pandas`, `numpy`, `scipy`, `matplotlib`)
- **Report Writing & Slides:** Microsoft Word, PowerPoint / PDF

## How to Reproduce the Analysis
1. Clone this repository and open the root project folder in a terminal.
2. Install the required Python libraries:
   ```bash
   pip install pandas scipy matplotlib