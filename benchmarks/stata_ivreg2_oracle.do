* Reproducible StataNow 19.5 SE oracle verification & timing script for ivreg2-silicon.
*
* Prerequisite: run `uv run --with pandas,numpy python3 scripts/build_data.py` to generate
* `data/raw/card_oracle.dta` and `data/raw/ak91_oracle.dta` from the pinned primary sources.
*
* Run from repository root:
*   stata-se -b do benchmarks/stata_ivreg2_oracle.do
*
* Notes:
*   - StataNow `ivregress` defaults omit finite-sample `small` scaling on IID, HC0, CL, and GMM SEs;
*     `vce(robust) small` and `vce(cluster ...) small` match HC1 and CRV1 respectively.
*   - `estat firststage` reports Cragg-Donald (IID) and robust/clustered first-stage F (KP rk Wald F for K_endog=1).
*   - `estat overid` reports Hansen J for two-step GMM.
*   - Fuller(1) and closed-form asymptotic chi2 Anderson-Rubin sets are NOT emitted by built-in `ivregress`;
*     those are verified independently in `tests/test_parity.py` via QR decomposition and matched C baselines.

clear all
set more off
set linesize 200

* =====================================================================
* 1. Card (1995) 1-Endogenous Specification (N = 3,010 NLS Young Men)
* =====================================================================
use "data/raw/card_oracle.dta", clear

timer clear 1
timer on 1
ivregress 2sls lwage exper expersq black south smsa (educ = nearc4 nearc2)
timer off 1
display "STATA_CARD1_BETA_2SLS_0=" %21.16g _b[educ]
display "STATA_CARD1_BETA_2SLS_1=" %21.16g _b[exper]
display "STATA_CARD1_BETA_2SLS_2=" %21.16g _b[expersq]
display "STATA_CARD1_BETA_2SLS_3=" %21.16g _b[black]
display "STATA_CARD1_BETA_2SLS_4=" %21.16g _b[south]
display "STATA_CARD1_BETA_2SLS_5=" %21.16g _b[smsa]
display "STATA_CARD1_BETA_2SLS_6=" %21.16g _b[_cons]
display "STATA_CARD1_SE_2SLS_IID_0=" %21.16g _se[educ]
estat firststage
matrix f1 = r(singleresults)
display "STATA_CARD1_FIRST_STAGE_F=" %21.16g f1[1,4]

ivregress 2sls lwage exper expersq black south smsa (educ = nearc4 nearc2), vce(robust)
display "STATA_CARD1_SE_2SLS_HC0_0=" %21.16g _se[educ]
estat firststage
matrix f1r = r(singleresults)
display "STATA_CARD1_KP_F_HC=" %21.16g f1r[1,4]

ivregress 2sls lwage exper expersq black south smsa (educ = nearc4 nearc2), vce(robust) small
display "STATA_CARD1_SE_2SLS_HC1_0=" %21.16g _se[educ]

ivregress liml lwage exper expersq black south smsa (educ = nearc4 nearc2)
display "STATA_CARD1_LAMBDA_LIML=" %21.16g e(kappa)
display "STATA_CARD1_BETA_LIML_0=" %21.16g _b[educ]
display "STATA_CARD1_SE_LIML_IID_0=" %21.16g _se[educ]

ivregress gmm lwage exper expersq black south smsa (educ = nearc4 nearc2), wmatrix(robust) vce(unadjusted)
display "STATA_CARD1_BETA_GMM_HC_0=" %21.16g _b[educ]
display "STATA_CARD1_SE_GMM_HC_0=" %21.16g _se[educ]
estat overid
display "STATA_CARD1_HANSEN_J_HC=" %21.16g r(HansenJ)

* =====================================================================
* 2. Card (1995) 2-Endogenous Clustered Specification (G = 18 clusters)
* =====================================================================
ivregress 2sls lwage exper expersq black south (educ smsa = nearc4 nearc2 smsa66 south66), vce(cluster cl_reg_smsa)
display "STATA_CARD2_BETA_2SLS_0=" %21.16g _b[educ]
display "STATA_CARD2_BETA_2SLS_1=" %21.16g _b[smsa]
display "STATA_CARD2_SE_2SLS_CL_0=" %21.16g _se[educ]

ivregress 2sls lwage exper expersq black south (educ smsa = nearc4 nearc2 smsa66 south66), vce(cluster cl_reg_smsa) small
display "STATA_CARD2_SE_2SLS_CRV1_0=" %21.16g _se[educ]

ivregress liml lwage exper expersq black south (educ smsa = nearc4 nearc2 smsa66 south66)
display "STATA_CARD2_LAMBDA_LIML=" %21.16g e(kappa)
display "STATA_CARD2_BETA_LIML_0=" %21.16g _b[educ]
display "STATA_CARD2_BETA_LIML_1=" %21.16g _b[smsa]

ivregress gmm lwage exper expersq black south (educ smsa = nearc4 nearc2 smsa66 south66), wmatrix(cluster cl_reg_smsa) vce(unadjusted)
display "STATA_CARD2_BETA_GMM_CL_0=" %21.16g _b[educ]
display "STATA_CARD2_SE_GMM_CL_0=" %21.16g _se[educ]
estat overid
display "STATA_CARD2_HANSEN_J_CL=" %21.16g r(HansenJ)

* =====================================================================
* 3. Angrist & Krueger (1991) 1980 Census (N = 329,509, 30 IVs, G = 51)
* =====================================================================
use "data/raw/ak91_oracle.dta", clear

* Construct 9 YOB controls (1931..1939) and 30 QOB x YOB excluded instruments (qob in 1..3)
forvalues yr = 31/39 {
    gen byte yob_`yr' = (yob == `yr')
}
forvalues yr = 30/39 {
    forvalues q = 1/3 {
        gen byte z_`yr'_`q' = (yob == `yr' & qob == `q')
    }
}

timer clear 11
timer on 11
ivregress 2sls lwklywge yob_31-yob_39 (educ = z_30_1-z_39_3)
timer off 11
display "STATA_AK91_BETA_2SLS_0=" %21.16g _b[educ]
display "STATA_AK91_SE_2SLS_IID_0=" %21.16g _se[educ]
estat firststage
matrix fa = r(singleresults)
display "STATA_AK91_FIRST_STAGE_F=" %21.16g fa[1,4]

timer clear 12
timer on 12
ivregress 2sls lwklywge yob_31-yob_39 (educ = z_30_1-z_39_3), vce(robust) small
timer off 12
display "STATA_AK91_SE_2SLS_HC1_0=" %21.16g _se[educ]
estat firststage
matrix far = r(singleresults)
display "STATA_AK91_KP_F_HC=" %21.16g far[1,4]

timer clear 13
timer on 13
ivregress 2sls lwklywge yob_31-yob_39 (educ = z_30_1-z_39_3), vce(cluster sob)
timer off 13
display "STATA_AK91_SE_2SLS_CL_0=" %21.16g _se[educ]
estat firststage
matrix fac = r(singleresults)
display "STATA_AK91_KP_F_CL=" %21.16g fac[1,4]

timer clear 14
timer on 14
ivregress liml lwklywge yob_31-yob_39 (educ = z_30_1-z_39_3)
timer off 14
display "STATA_AK91_LAMBDA_LIML=" %21.16g e(kappa)
display "STATA_AK91_BETA_LIML_0=" %21.16g _b[educ]
display "STATA_AK91_SE_LIML_IID_0=" %21.16g _se[educ]

timer clear 15
timer on 15
ivregress gmm lwklywge yob_31-yob_39 (educ = z_30_1-z_39_3), wmatrix(robust) vce(unadjusted)
timer off 15
display "STATA_AK91_BETA_GMM_HC_0=" %21.16g _b[educ]
display "STATA_AK91_SE_GMM_HC_0=" %21.16g _se[educ]
estat overid
display "STATA_AK91_HANSEN_J_HC=" %21.16g r(HansenJ)

timer clear 16
timer on 16
ivregress gmm lwklywge yob_31-yob_39 (educ = z_30_1-z_39_3), wmatrix(cluster sob) vce(unadjusted)
timer off 16
display "STATA_AK91_BETA_GMM_CL_0=" %21.16g _b[educ]
display "STATA_AK91_SE_GMM_CL_0=" %21.16g _se[educ]
estat overid
display "STATA_AK91_HANSEN_J_CL=" %21.16g r(HansenJ)

timer list
