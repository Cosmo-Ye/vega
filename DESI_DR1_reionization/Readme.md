In this directory, there are our own scripts to do the DESI DR1 reanalysis work with reionization model.

Notice that, to include the reionization relics effect, we did some modifications in **vega/vega/power_spectrum.py**, adding functions **compute_reionization_yukawa**, **complete_reionization** and **complete_reionization_cross** to inject P_m,psi to Lyman-alpha forest power spectrum. To make it clear, we add the green curve (reionization power spectrum) to the blue curve (Lyman-alpha power spectrum), as shown below: ![pk_visual.png](https://github.com/Cosmo-Ye/vega/blob/reproduce/DESI_DR1_reionization/analysis/pk_visual.png)

The directory **analysis** is created to visualize and analyze the results of Vega for our runs, i.e., the reproduced DESI DR1 results and new results obtained by adding reionization effect.

The directory **emulator** is created to do the inference of reionization timeline based on the Vega runs.

Besides, here are several config files (the ***.ini** files) and job scripts (the ***.pbs** files) which are used to run the key steps of workflow on the cluster.
