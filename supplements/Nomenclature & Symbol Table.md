This is the supplemental Nomenclature & Symbol Table for the DB-LSM manuscript : 
## 1. Nomenclature (Acronyms) 

| Abbr     | Terminology                                                    |
| -------- | -------------------------------------------------------------- |
| TO       | Topology Optimization                                          |
| SIMP     | Solid Isotropic Material Penalization                          |
| LSM      | Level Set Method                                               |
| LSF      | Level Set Function                                             |
| TPF      | Threshold Projection Filter                                    |
| DB       | Density Bridged                                                |
| DB-LSM   | Density-Bridged Level Set Method                               |
| OC       | Optimization Criteria                                          |
| OC+elem  | OC solver with element-wise sensitivity transfer               |
| MMA      | method of moving asymptotes                                    |
| MMA+grad | MMA solver with gradient-based sensitivity transfer            |
| SDF      | signed distance function                                       |
| KKT      | Karush-Kuhn-Tucker                                             |
| H-J      | Hamilton-Jacobi                                                |
| RBF      | Radial Basis Function                                          |
| AM       | Additive Manufacturing                                         |
| AC       | Allen-Cahn                                                     |
| OIA      | Objective Improvement Asymmetry                                |
| CV       | Coefficient of Variation                                       |
| LSM-AHF  | Level Set Topology Optimization with Autonomous Hole Formation |
| MND      | Measure of None Discreteness                                   |
| RVE      | Representative Volume Element                                  |
| STL      | Standard Tessellation Language                                 |
| ODE-LSD  | ODE-based level set density method                             |
| BCC      | body-centered cubic                                            |

## 2. Symbolic Representations   
#### 1. Mechanics and Elasticity

| Symbol           | Meaning                                               |
| ---------------- | ----------------------------------------------------- |
| $D$              | design domain                                         |
| $\Omega$         | solid region                                          |
| $\Omega_{0}$     | initial solid region                                  |
| $\Omega_{s}$     | solid region                                          |
| $\Gamma$         | surface                                               |
| $l$              | length of geometry                                    |
| $L$              | sliding-window length of the Plateau Detector         |
| $d$              | dimension of the space                                |
| $h$              | mesh diameter                                         |
| $z$              | center of the induced hole                            |
| $N$              | normal vector of the surface                          |
| $\omega$         | unit disk/ball for topological derivatives            |
| $\mathcal{T}$    | finite element mesh                                   |
| $N_e$            | number of elements                                    |
| $v$              | element volume                                        |
| $V_\Omega$       | discrete form of element volumes                      |
| $\tau$           | surface traction                                      |
| $r$              | density filter radius                                 |
| $\rho$           | density                                               |
| $\tilde{\rho}$   | filtered density                                      |
| $\hat{\rho}$     | projected density                                     |
| $H^{1}$          | Sobolev Space                                         |
| $E$              | stiffness / Young's modulus                           |
| $E_{ijkl}$       | components of the stiffness tensor                    |
| $\nu$            | Poisson's ratio                                       |
| $\boldsymbol{u}$ | displacement field                                    |
| $\sigma$         | stress tensor                                         |
| $\varepsilon$    | strain tensor                                         |
| $\boldsymbol{F}$ | force vector                                          |
| $b$              | body force density                                    |
| $V$              | space of kinematically admissible displacement fields |
| $\mathbf{K}$     | global stiffness matrix                               |
| $\boldsymbol{U}$ | displacement vector/matrix                            |
| $\mathbf{k}_{0}$ | element stiffness matrix (computed by $E_{0}$)        |

#### 2.  Objective, Constraints, and Optimization

| Symbol              | Meaning                                           |
| ------------------- | ------------------------------------------------- |
| $J$                 | objective compliance                              |
| $\mathcal{J}$       | arbitrary objective function                      |
| $F$                 | right-hand side of compliance $J$                 |
| $\mathcal{L}$       | Lagrangian                                        |
| $\Lambda$           | Lagrange multiplier                               |
| $\mathcal{V}$       | volume result for constraint                      |
| $\mathcal{V}_{up}$  | upper volume bound/result                         |
| $\mathcal{V}_{low}$ | lower volume bound/result                         |
| $\mathcal{V}_{obj}$ | objective-related volume quantity                 |
| $V_f$               | volume proportion constraint                      |
| $V_s$               | solid fraction                                    |
| $V_{\Omega}$        | discrete volume of design region                  |
| $\ell$              | power term of the convolutional type filter       |
| $\xi$               | MMA variable                                      |
| $c$                 | volume constraint                                 |
| $p$                 | SIMP penalty                                      |
| $B_e$               | gradient-related optimality condition ratio in OC |
| $m$                 | moving bound in OC                                |
| $\mu$               | exponential term in OC                            |
| $s_J$               | objective improvement                             |
| $\sigma_J$          | variation                                         |
| $\beta_J$           | shape sensitivity density                         |
| $k$                 | the iteration number                              |
| $k^{\mathrm{th}}$   | iteration threshold to enforce the volume         |
| $g$                 | general constraint in MMA                         |

#### 3. Level Set, Topological Derivatives, and Mapping

| Symbol             | Meaning                                                                      |
| ------------------ | ---------------------------------------------------------------------------- |
| $\phi$             | level set function                                                           |
| $\boldsymbol{V}$   | velocity function in LSM                                                     |
| $\boldsymbol{V}_n$ | normal velocity                                                              |
| $t$                | pseudo-time parameter in LSM / Allen-Cahn filter                             |
| $\mathscr{T}$      | topological derivative                                                       |
| $\mathscr{P}$      | normalization factor for topological derivative                              |
| $\mathscr{M}$      | normalization factor in LSM                                                  |
| $\theta$           | iso-density threshold                                                        |
| $r_s$              | surface-solid ratio                                                          |
| $\kappa$           | regularization factor in LSF                                                 |
| $\alpha, \gamma$   | parameters in mapping function                                               |
| $\beta$            | steepness of mapping function                                                |
| $\beta_{0}$        | initial value of steepness of mapping function, often set as 8 to 10.        |
| $\delta_m$         | exclusion margin in mapping                                                  |
| $\mathcal{B}$      | boundary factor                                                              |
| $H$                | Heaviside function                                                           |
| $\mathcal{H}$      | volume constraint mapping function                                           |
| $\beta$            | steepness of volume constraint mapping function                              |
| $\mathcal{H}_g$    | modified mapping to ensure smooth gradient transfer                          |
| $\mathcal{B}_{g}$  | modified boundary factor (performed as approximation of normalized gradient) |

#### 4. Filters and Projection Functions

| Symbol                  | Meaning                                            |
| ----------------------- | -------------------------------------------------- |
| $w$                     | weights in convolution-type filter                 |
| $W$                     | double-well function in Allen-Cahn filter          |
| $s$                     | variable for filters                               |
| $\varsigma$             | sigmoid function                                   |
| $\mathcal{F}$           | threshold projection filter                        |
| $\mathcal{F}_p$         | projection filter                                  |
| $\delta_{\mathrm{tpf}}$ | offset of threshold projection filter              |
| $\eta_{t}$              | volume threshold in threshold projection filter    |
| $\eta_p$                | threshold parameter in projection filter           |
| $\beta_p$               | steepness of projection filter                     |
| $\beta_t$               | steepness of threshold projection filter           |
| $\mathcal{N}$           | auxiliary variables in threshold projection filter |
| $\mathcal{D}$           | auxiliary variables in threshold projection filter |

### 5. Allen-Cahn and Nucleation Terms 

| Symbol         | Meaning                                    |
| -------------- | ------------------------------------------ |
| $\backepsilon$ | diffusion coefficient in Allen-Cahn filter |
| $\alpha_{AC}$  | scaling factor of Allen-Cahn filter        |
| $T$            | total time in Allen-Cahn filter            |
| $W$            | double-well function                       |
| $f$            | derivative of double-well function         |
| $\mathscr{F}$  | nucleation indicator function              |
| $\mathcal{K}$  | nucleation penalty factor                  |
| $\zeta$        | nucleation scale factor                    |

#### 6.  Functional and Numerical Symbols

| Symbol                  | Meaning                           |
| ----------------------- | --------------------------------- |
| $\boldsymbol{w}$        | virtual displacement              |
| $\boldsymbol{\upsilon}$ | test function                     |
| $\epsilon$              | small positive numerical constant |
| $\epsilon_{V}$          | volume fraction error             |
| $\delta$                | Dirac delta function              |


* $\epsilon$ denotes a small positive numerical constant ($\epsilon \ll  1$). It's different across different application, but the purpose is often maintain the numerical stability of computation 
