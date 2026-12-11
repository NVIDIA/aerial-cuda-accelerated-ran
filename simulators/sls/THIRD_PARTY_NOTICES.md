# Third-party notices

Third-party components retain their own copyright notices and license terms.
The project's Apache License 2.0 does not replace these terms.

## NVIDIA documentation branding

The NVIDIA logo SVGs and NVIDIA Sans/Roboto Mono WOFF2 files under `fern/assets/`
are copied without modification from the NVIDIA AODT documentation assets in
revision `fe125b0501578e65fdd312433e716edeacab7a7a`.

- The NVIDIA logo SVGs retain their upstream NVIDIA copyright and
  `LicenseRef-NvidiaProprietary` notices.
- `NVIDIASans.woff2` and `NVIDIASans_Italic.woff2` retain their embedded notice:
  "Copyright 2022 NVIDIA Corporation. Modification of this file requires prior
  written permission from NVIDIA Corporation."
- `RobotoMono.woff2` retains its embedded attribution: Copyright 2015 The Roboto
  Mono Project Authors (https://github.com/googlefonts/robotomono). It is licensed
  under the Apache License, Version 2.0; the complete license text is included in
  the project's `LICENSE.txt` file.

The project's Apache license does not relicense NVIDIA proprietary branding or
fonts. Preserve the original files and their notices when distributing the
documentation assets.

## Material for MkDocs

- Project: [Material for MkDocs](https://github.com/squidfunk/mkdocs-material).
- Upstream reference: version 9.7.6, the version selected in `uv.lock` when the
  customized header was introduced.
- Original file: `src/templates/partials/header.html`, available in the
  [upstream 9.7.6 source](https://github.com/squidfunk/mkdocs-material/blob/9.7.6/src/templates/partials/header.html).
- Modified file: `docs/overrides/partials/header.html`.
- Copyright (c) 2016-2025 Martin Donath <martin.donath@squidfunk.com>.
- License: MIT; the complete text follows below.
- NVIDIA modifications reorganize the site identity, search and theme controls,
  and repository branch link in the documentation header.

The template retains the upstream copyright, permission notice, and warranty
disclaimer. The documentation theme also supplies its own assets during builds;
preserve the applicable notices when distributing those assets.

```text
Copyright (c) 2016-2025 Martin Donath <martin.donath@squidfunk.com>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to
deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
IN THE SOFTWARE.
```
