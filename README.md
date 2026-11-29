# Mac Studio – Engineering & KI-Evaluation

Lokale Streamlit-Anwendung zur technischen und wirtschaftlichen Evaluation verschiedener
Apple-Mac-Studio-Konfigurationen als Entscheidungsgrundlage für eine Firmenanschaffung
in einem Ingenieurbüro mit fünf Mitarbeitern.

Die Anwendung bewertet Anschaffungskosten, Arbeitsspeicher, Massenspeicher, Rechenleistung,
Energieverbrauch, Wiederverkaufswert und Wirtschaftlichkeit. Sie dient als universelle
Engineering-Workstation mit zentral bereitgestellten KI-Diensten (lokale Inferenz,
ChatGPT-Alternative, KI-Agenten, Bildgenerierung, Photogrammetrie, QGIS, Vectorworks,
PostgreSQL/PostGIS, Docker).

## Features

- **Übersichts-Dashboard** mit KPI-Karten, RAM-/SSD-Bewertung und Vergleichstabelle aller sechs Varianten
- **Hardwarevergleich** mit bearbeitbaren Warenkorbdaten (dynamische Netto-Berechnung)
- **Anwendungen & RAM** mit aktivierbaren Workloads, Sicherheitsreserve und gestapeltem RAM-Diagramm
- **KI-Modelle & Agenten** mit Modellgewichten, KV-Cache, Agentenprozessen und Anwendungsfällen
- **Photogrammetrie / WebODM** mit linearer RAM-Interpolation und zeitlicher Betriebstrennung
- **SSD- & Massenspeicherplanung** (interne SSD, externe Thunderbolt-NVMe, NAS)
- **Vereinfachte KI-Performance** (theoretisches Speicherbandbreitenmodell)
- **Energieverbrauch** (inkl. differenzierter Lastzustände)
- **Wiederverkauf & Generationswechsel** (Restwertkurven, Upgrade-Vergleich)
- **Wirtschaftlichkeit & Amortisation** (Break-even-Diagramm)
- **Strategievergleich** über 5 Jahre (inkl. Generationswechsel)
- **Vordefinierte Nutzungsszenarien** (7 Presets, anschließend anpassbar)
- **Technische Informationsseite** zur späteren Plattformarchitektur
- **Export** als JSON/CSV, Szenarien-Import/-Export, Wiederherstellung der Standardwerte

Vollständig offline nutzbar; nur die initiale Installation der Abhängigkeiten benötigt Internetzugang.
Keine externe Datenbank, keine kostenpflichtigen APIs.

## Voraussetzungen

- Python 3.12 oder neuer (getestet mit 3.14)

## Installation & Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Im Browser öffnet sich die Anwendung unter `http://localhost:8501`.

## Projektstruktur

```text
mac-studio-evaluation/
├── app.py                  # Streamlit-Oberfläche
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/config.toml
├── config/
│   ├── hardware.json       # Hardware- und Warenkorbdaten
│   ├── defaults.json       # Globale Standardwerte
│   └── scenarios.json      # Vordefinierte Nutzungsszenarien
├── src/
│   ├── calculations.py     # Reine Berechnungsfunktionen
│   ├── hardware.py         # Hardware-Laden/Validierung
│   ├── workloads.py        # Ressourcenaggregation
│   ├── economics.py        # TCO, Restwert, Amortisation, Strategien
│   ├── charts.py           # Plotly-Diagramme
│   ├── export.py           # JSON/CSV-Export
│   ├── format.py           # Deutsche Formatierung
│   └── state.py            # Zustandsverwaltung, Szenarien
└── tests/
    ├── test_calculations.py
    └── test_economics.py
```

## Tests

```bash
pytest -q
```

Alle Berechnungen (Netto/Brutto, RAM, Modellgewichte, KV-Cache, WebODM-Interpolation,
SSD, Energie, Restwert, TCO, Amortisation, Generationswechsel, zeitliche Trennung) sind
durch automatisierte Tests abgedeckt.

## Datenqualität

Die Anwendung unterscheidet ausdrücklich zwischen konkreten Warenkorbdaten, rechnerisch
abgeleiteten Preisen, vorläufigen technischen Annahmen, geschätztem Ressourcenverbrauch,
wirtschaftlichen Szenarien und (leeren) Benchmarktabellen. Schätzungen werden nie als
Messwerte oder Herstellerangaben ausgegeben. Speicherbandbreiten und Leistungsaufnahmen
sind vorläufige Planungsannahmen.

## Einschränkungen

- Alle RAM-, Energie- und Restwertwerte sind Planungsannahmen bzw. Szenarien, keine
  gemessenen Werte oder garantierten Anforderungen.
- Das KI-Performance-Modell ist ein theoretisches Speicherbandbreitenmodell, kein Benchmark.
- Die eigentliche KI-Plattform wird in diesem Projekt nicht implementiert (nur Dokumentation).