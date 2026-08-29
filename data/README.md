# Data directory

Small frozen inputs required by the released figure renderers are tracked
under:

    data/
      frozen/
        5glena_pilot/

The 5G-LENA pilot directory contains 160 CSV files: epoch-level and summary
records for eight policies, two workloads, and five paired seeds. These files
are retained for figure audit; native regeneration still requires the
documented ns-3.48/5G-LENA 5.0 environment.

Downloaded and sensitive data are not tracked by Git. The expected optional
layout is:

    data/
      external/
        ran_traces/
          6gpath_ran_kafka.csv
          oai_ran_kpm/

See `docs/DATA.md` for DOI, license, provenance, privacy, and publication
rules. The controlled smoke experiment requires no external data.
