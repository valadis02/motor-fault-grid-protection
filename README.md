# Ο κινητήρας ως φορτίο: από την ηλεκτρική υπογραφή της βλάβης στην προστασία του δικτύου

Κώδικας της εργασίας. Εξετάζει ποιες βλάβες βιομηχανικών κινητήρων φαίνονται στην ενεργό και άεργο
ισχύ, στην ασυμμετρία και στις αρμονικές, πώς ανιχνεύονται έγκαιρα με μηχανική μάθηση και πόσο
ωφελεί αυτό τον διαχειριστή του δικτύου και τη βιομηχανία.

| Ανάλυση | Κινητήρες | Σενάριο | Δεδομένα |
|---|---|---|---|
| Υπολογισμοί (εκκίνηση, απώλεια φάσης, τριβές) | 37 kW, 373 kW, 1,68 MW | `run_large_motors.py` | καμία λήψη |
| Βλάβες σε αντλίες (μετρημένο) | 11 και 22 kW | `prepare_pumps.py`, `run_pumps.py` | 21 GB, χειροκίνητα |
| Συμπιεστής σε λειτουργία (μετρημένο) | μετρό του Πόρτο | `run_compressor.py` | χειροκίνητα |
| Σύγκριση μεθόδων ML στις αντλίες και στον συμπιεστή (μετρημένο) | όπως παραπάνω | `run_ml_real.py` | όπως παραπάνω |
| Σύγκριση μεθόδων ML στην παροχή 40 βιομηχανιών (προσομοιωμένο) | 37 kW έως 1,68 MW | `run_grid_ml.py` | καμία λήψη |
| Έλεγχος ρύθμισης ψευδών συναγερμών (Πίνακας 4) | όπως παραπάνω | `check_calibration.py` | καμία λήψη |
| Επιβάρυνση της τάσης που αποφεύγεται (υπολογισμένο) | 37 kW έως 1,68 MW | `run_benefit.py` | καμία λήψη |
| Υπερφόρτωση γραμμής 20 kV από κινητήρα σε βλάβη (υπολογισμένο) | 1,68 MW | `run_feeder_protection.py` | καμία λήψη |
| Ένα έτος στο δίκτυο αναφοράς CIGRE MV, σύγκριση μεθόδων (προσομοιωμένο) | 11 βιομηχανίες | `run_year.py` | καμία λήψη |
| Εργαστηριακός κινητήρας (μετρημένο) | 0,2 kW | `download_data.py`, `run_experiments.py` | 720 MB, αυτόματα |

## Εκτέλεση

```bash
pip install -r requirements.txt
python scripts/run_large_motors.py
python scripts/run_benefit.py
python scripts/run_feeder_protection.py
python scripts/run_grid_ml.py          # περίπου 1 λεπτό σε 4 πυρήνες
python scripts/run_year.py             # 10 έτη, περίπου 4 λεπτά σε 4 πυρήνες

python scripts/download_data.py        # figshare, με έλεγχο MD5
python scripts/run_experiments.py

python scripts/run_compressor.py       # θέλει data/metropt3.csv
python scripts/prepare_pumps.py /διαδρομή/Electric
python scripts/run_pumps.py            # θέλει data/pumps/*.npy

python scripts/run_ml_real.py          # μετά τα run_pumps.py και run_compressor.py

python scripts/make_figures.py         # γράφει results/figures/
python scripts/make_diagrams.py && node scripts/svg2pdf.js   # σχηματικές εικόνες, θέλει playwright
python -m pytest tests
```

Οι πίνακες αποτελεσμάτων υπάρχουν ήδη στον φάκελο `results/`, οπότε δεν χρειάζεται να κατέβουν τα
δεδομένα για να ελεγχθούν οι αριθμοί.

## Δεδομένα (δεν αναδιανέμονται εδώ)

- **Αντλίες:** Bruinsma κ.ά., Data in Brief 52, 109987 (2024). Αρχεία:
  [doi:10.4121/2b61183e-c14f-4131-829b-cc4822c369d0](https://doi.org/10.4121/2b61183e-c14f-4131-829b-cc4822c369d0).
  Αποσυμπιέστε το `Dataset.7z` και δώστε στο `prepare_pumps.py` τον φάκελο `Electric`.
- **Συμπιεστής:** MetroPT-3, [doi:10.24432/C5VW3R](https://doi.org/10.24432/C5VW3R). Αποθηκεύστε το
  CSV ως `data/metropt3.csv`.
- **Εργαστηριακός κινητήρας:** Thomas κ.ά., Scientific Data 12, 1468 (2025). Αρχεία:
  [doi:10.6084/m9.figshare.27216219](https://doi.org/10.6084/m9.figshare.27216219).
- **Παράμετροι μεγάλων κινητήρων:** S. D. Sudhoff, σημειώσεις EE595S, Purdue University (κατά Krause).

## Δομή

- `motorgrid/`: φόρτωση δεδομένων, υπολογισμός μεγεθών, μοντέλο ασύγχρονου κινητήρα (`machine.py`)
- `scripts/`: τα πειράματα και τα γραφήματα
- `results/`: πίνακες και γραφήματα
- `tests/`: έλεγχοι σε συνθετικά σήματα και του μοντέλου
