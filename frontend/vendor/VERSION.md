# Vendored library

- Chart.js 4.6.2, file `chart.umd.min.js` (from `dist/` of the official npm package `chart.js@4.6.2`).
- Licence: MIT (`LICENSE-chartjs.md`).
- Source: https://registry.npmjs.org/chart.js/-/chart.js-4.6.2.tgz. The tarball's SHA-512 matched the
  registry's `dist.integrity` before the file was extracted.
- SHA-256 of `chart.umd.min.js`: `3f288f4f26882c26b58931fb586a9b4f30370b5de38d69dc005b0bd05b08e113`
  (`tests/test_frontend.py` checks it, so an edited copy is noticed).
- Kept inside `frontend/` so the page works offline. To upgrade, download the new file, update this note and the hash in the test.
