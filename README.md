# Testing Different Sets Of Inital Conditions 

* Currently only doing density. 

* What variables will I inevtiably need: 
    (Dual Energy Formalism)
    char *DensName    = "Density";
    char *TEName      = "TotalEnergy"; (total energy of baryons thermal+kinetic+magentic)(total energuy for hydro solver)
    char *GEName      = "GasEnergy"; (internal energy) (proxy for pressure) (total energy-kinetic and magenetic)
    char *Vel1Name    = "x-velocity";
    char *Vel2Name    = "y-velocity";
    char *Vel3Name    = "z-velocity";
    char *CRName      = "CREnergyDensity";
    char *ElectronName = "Electron_Density";
    char *HIName    = "HI_Density"; (Rough Approximation (with Grackle?)) (Claire table for species fractions?)(Start approximately at equillibrium)
    char *HIIName   = "HII_Density";
    char *HeIName   = "HeI_Density";
    char *HeIIName  = "HeII_Density";
    char *HeIIIName = "HeIII_Density";
    char *HMName    = "HM_Density";
    char *H2IName   = "H2I_Density";
    char *H2IIName  = "H2II_Density";
    char *DIName    = "DI_Density";
    char *DIIName   = "DII_Density";
    char *HDIName   = "HDI_Density";
    char *MetalName   = "Metal_Density";       (set metal density)
    char *MetalIIName = "MetalSNII_Density";
    char *MetalIaName = "MetalSNIa_Density";
    char *MetalAGBName = "MetalAGB_Density";
    char *MetalNSMName = "MetalNSM_Density";
    char *BxName      = "Bx";
    char *ByName      = "By";
    char *BzName      = "Bz";
    char *PhiName     = "Phi";