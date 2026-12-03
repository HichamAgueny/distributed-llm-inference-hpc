# Cluster profiles

`olivia/` contains the reference site's configuration. For a new cluster, adapt both launchers' Slurm resources, CPU affinities, MPI/PMIx, GPU device isolation, library bindings and network provider. The launchers currently explicitly source the Olivia profile; merely creating another directory does not switch systems.
