# MSMT-CSD_INR
Code base used in *"Implicit Neural Representation of Multi-shell Constrained
Spherical Deconvolution for Continuous Modeling of Diffusion MRI"*

Please cite:
Hendriks, Tom, Anna Vilanova, and Maxime Chamberland. 
"Implicit Neural Representation of Multi-shell Constrained Spherical Deconvolution for Continuous Modeling of Diffusion MRI." 
Imaging Neuroscience (2025).

### Note  
This repository contains a runnable example of the code used for our work mentioned above.
It has been cleaned, and reduced in size to provide a more usable end product.
We have not rigorously tested this repository, so if any issues occur, please let me know.  

### Known issues
None currently known.  Previously reported issues that have been resolved (**need to validate**):

- **Multi-shell b0 weighting** — the loss weight for b0 was hardcoded for
  exactly 2 equal-sized non-b0 shells.  It is now derived from the actual
  number of non-b0 shells in `config["shells"]`.
- **Single b0 in multi-shell output** — only the mean b0 was returned, not
  placed at all original b0 positions in the reconstructed DWI series.
  The full DWI is now reconstructed with the predicted b0 broadcast to every
  original b0 volume slot.
- **B-vector orientation / image strides** — FSL b-vectors are in image voxel
  space.  They are now rotated to world/scanner space using the NIfTI affine
  before being used as diffusion-encoding directions, ensuring correct FOD
  orientation when visualised in MRtrix3.
