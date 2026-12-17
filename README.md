# SignalTwin

SignalTwin is a Streamlit dashboard for comparing radio coverage at 3.5 GHz
in the Munich scene from NVIDIA Sionna RT. It ranks ten scenarios across
five antenna locations and two transmit power levels per location.

Adjust the received signal threshold and the weights for overall coverage,
priority zone coverage, and transmit power. Use the interactive 3D map to
see where the recommended configuration leaves gaps in coverage.

## Run the dashboard

The repository includes the simulation results and 3D mesh in
`signaltwin_results/`. You can explore them without an API key or Sionna RT.

With Python 3.12 and Git installed, run these commands in PowerShell on Windows.

```powershell
git clone https://github.com/Vi0ma/SignalTwin.git
cd SignalTwin
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run signaltwin.py
```

## Explore the sample results

At the default threshold of −90 dBm, the North-East scenario at 23 dBm
ranks first. The table shows how it compares with the reference scenario.

| Metric | Reference | North-East |
| --- | ---: | ---: |
| Overall coverage | 53.88% | 79.94% |
| Priority zone coverage | 43.89% | 86.81% |
| Transmit power | 1.00 W | 0.20 W |

The priority zones are fictional. Simulated signal levels do not guarantee
service quality in the field.

## Run new simulations

To test custom layouts with one to four antennas, install Sionna RT and
restart the dashboard. Simulations require a supported NVIDIA GPU and driver
or a working LLVM CPU backend.

```powershell
.venv\Scripts\python.exe -m pip install sionna-rt==2.2.1
```

To regenerate the ten scenarios and local PNG renders, run the command below.
It overwrites the simulation results in `signaltwin_results/`.

```powershell
.venv\Scripts\python.exe signaltwin.py --simulate
```

## Enable Groq explanations (optional)

By default, SignalTwin generates explanations locally in Python. To use
Groq, copy `.env.example` to `.env` if you do not already have one.
Set `GROQ_API_KEY` in that file and optionally choose a model with `LLM_MODEL`.
Keep `.env` private.

With a key configured, selecting **Explain recommendation** sends simulation
data to Groq. The application requests an explanation in English.
