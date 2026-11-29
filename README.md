# StripClock

StripClock is a local workspace for photographing and reading paper recorder cards. It measures the dark pen trace and the blue printed grid in native detector coordinates. It retains original photographs and optional detector masks with reproducible findings.

Run `docker compose up --build -d` and open `http://127.0.0.1:8237/`. On offline hosts use a local Python 3.11 image and put the pinned wheels in `.wheelhouse/`. The Compose volume retains captures and saved results.

- Open the synthetic T-8 chart or import a clearly labelled recorder card. Import the original detector mask if some pixels are unavailable.
- In **Pen station ledger**, mark the earlier pen, the later pen and the separate printed zero in that order. Record the nominal detector rows per chart division, then save the measured native columns.
- In **Pen card repeat**, choose the saved stations on a chart photographed on the same native grid. The report reads the three fixed columns and places any missing original reading separately from chart coverage.
- For a multi-channel dot strip, open **Multi-channel dot strip transcription**. Mark the first-beat, zero-row cell centre and give the column/row pitches, reading range, first-beat row of every shaft, the maximum per-beat row move and the maximum consecutive move difference. Each shaft is assigned one original dark dot per beat; the channels together cover every dot exactly once, and two shafts sharing a cell still count as one visible dot. Old check slips are retained where they fit; any slip that conflicts with the adopted table is listed for withdrawal. A grid cell without measured pixels blocks the transcription until the card is rescanned. Save finding stores the adopted channel table and grid guidance for reuse on your own original cards.
- In **Separate-channel strip replay**, open the adopted channel table and give each replay band's shaft number, first-beat column and zero row. The band paper is checked with the same pitches and dark ink threshold; confirmed wrong shafts or wrong rows are reported with the shaft, beat and seen row, while cells missing from the scan are held separately as pending rescans.
- Use **Printed grid ledger** to save a fixed printed area. In **Printed grid repeat**, choose the saved area to inspect print strength and native coverage on a repeat photograph.
- A saved finding can be verified, reproduced, downloaded or exchanged with the source photographs and support masks.

The bundled example is procedural. The tool reads cropped detector columns and addresses recorded chart evidence. It does not infer missing ink, register a rotated image, or interpret a chart's subject matter.
