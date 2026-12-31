# Third-Party Notices and Attribution

CLADON builds upon and distributes components derived from the following open-source projects and scientific resources.

---

## Meta FAIR ESM-2 (`facebook/esm2_t12_35M_UR50D`)

The protein encoder weights (`cladon_esm35.pt`, downloaded on first use) incorporate a fine-tuned 12-layer, 33.5M-parameter **ESM-2** transformer backbone (`facebook/esm2_t12_35M_UR50D`) originally trained and released by Meta Platforms, Inc. (FAIR) under the MIT License, together with lightweight projection heads trained for local 3Di structural-state and position-specific scoring matrix (PSSM) prediction.

- **Citation:** Zeming Lin, Halil Akin, Roshan Rao, Brian Hie, Zhongkai Zhu, Wenting Lu, Nikita Smetanin, Robert Verkuil, Ori Kabeli, Yaniv Shmueli, Allan dos Santos Costa, Maryam Fazel-Zarandi, Tom Sercu, Salvatore Candido, Alexander Rives. *Evolutionary-scale prediction of atomic-level protein structure with a language model.* **Science** 379(6637), 1123–1130 (2023). https://doi.org/10.1126/science.ade2574
- **Source repository:** https://github.com/facebookresearch/esm

```text
MIT License

Copyright (c) Meta Platforms, Inc. and affiliates.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Foldseek 3Di Structural Alphabet

CLADON's optional structural-alignment channel uses the 20-letter **3Di** local tertiary-interaction alphabet introduced by Foldseek.

- **Citation:** Michel van Kempen, Stephanie S. Kim, Charlotte Tumescheit, Milot Mirdita, Jeongjae Lee, Cameron L. M. Gilchrist, Johannes Söding, Martin Steinegger. *Fast and accurate protein structure search with Foldseek.* **Nature Biotechnology** 42, 243–246 (2024). https://doi.org/10.1038/s41587-023-01773-0
- **Source repository:** https://github.com/steineggerlab/foldseek
