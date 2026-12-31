/*
 *  entropy_Gaussian_single.c
 *  
 *  to compute Shannon entropy assuming Gaussian statistics 
 *
 *  Created by Nicolas Garnier on 2022/10/10.
 *  Copyright 2012-2022 ENS-Lyon - CNRS. All rights reserved.
 *
 */

#include <math.h>               // for fabs and log
#include <string.h>
#include <gsl/gsl_statistics_double.h>
#include <gsl/gsl_errno.h>      // for relative entropy
#include <gsl/gsl_blas.h>       // for Cholesky decomposition (relative entropy)
#include <gsl/gsl_linalg.h>     // for Cholesky decomposition (relative entropy)

#include "library_commons.h"    // definitions of nb_errors, and stds
#include "library_matlab.h"     // compilation for Matlab
#include "math_tools.h"

#ifndef M_PI
#define M_PI (3.14159265358979323846264338327950288)
#endif

#define noDEBUG	                // for debug information, replace "noDEBUG" by "DEBUG"
#define noDEBUG_EXPORT
#define LOOK 17 	            // for debug also (of which point(s) will we save the data ?)



/****************************************************************************************/
/* computes Shannon entropy, using Gaussian statistics assumption                       */
/*                                                                                      */
/* this version is for n-dimentional systems                                            */
/*                                                                                      */
/* this version does not support embedding per se, but can be used by a wrapper which   */
/* embedds the data (the function "compute_entropy_Gaussian()" being exactly this)      */
/*                                                                                      */
/* x   contains all the data, which is of size n*nx                                     */
/* nx  is the number of points in time                                                  */
/* n   is the dimensionality                                                            */
/*                                                                                      */
/* data is ordered like this :                                                          */
/* x1(t=0)...x1(t=nx-1) x2(t=0) ... x2(t=nx-1) ... xn(t=0) ... xn(t=nx-1)               */
/*                                                                                      */
/* 2012-02-27, fork from "compute_entropy_ann"                                          */
/****************************************************************************************/
double compute_entropy_nd_Gaussian(double *x, int npts, int n)
{	register int i,j;
	double h=my_NAN;
	double *M, det;
    
    M=(double*)calloc(n*n, sizeof(double));
    nb_errors_local=0;
    
    for (i=0; i<n; i++)
    {   M[i+n*i] = gsl_stats_variance(x+i*npts, 1, npts);
        for (j=i+1; j<n; j++)
        {   M[i+n*j] = gsl_stats_covariance(x+i*npts, 1, x+j*npts, 1, npts);
            M[j+n*i] = M[i+n*j];   // symetrical matrix
        }
    }  
    det = determinant(M, n);

    if (det>0.0) h = (double)n/2.*(1. + log(2.*M_PI)) + 1./2.*log(det);
    else printf("[compute_entropy_nd_Gaussian] negative det : %f\n", det);
    
	last_npts_eff_local = npts;
	free(M);
	return(h);
} /* end of function "compute_entropy_nd_ann" *******************************************/



/****************************************************************************************/
/* computes relative entropy, using Gaussian statistics assumption                      */
/*                                                                                      */
/* this version is for 1-dimentional systems                                            */
/*                                                                                      */
/* this version does not support embedding per se, but can be used by a wrapper which   */
/* embedds the data (the function "compute_entropy_Gaussian()" being exactly this)      */
/*                                                                                      */
/* x,y    contain all the data, which is of size n*nx                                   */
/* nx,ny  are the number of points in time                                              */
/* n      is the dimensionality                                                         */
/* method is an integer to choose between cross entropy (0) or relative entropy (1)     */
/*                                                                                      */
/* data is ordered like this :                                                          */
/* x1(t=0)...x1(t=nx-1) x2(t=0) ... x2(t=nx-1) ... xn(t=0) ... xn(t=nx-1)               */
/*                                                                                      */
/* 2025-02-17, new function, working for n=1 only                                       */
/* 2026-12-31, cross entropy corrected                                                  */
/****************************************************************************************/
double compute_relative_entropy_1d_Gaussian(double *x, int npts_x, double *y, int npts_y, int n, int method)
{	register int i,j;
	double KLdiv=my_NAN, H=my_NAN;
	double *M_x, det_x, det_y, m_x, m_y;
    
    if (n!=1) 
    {   printf("[compute_relative_entropy_1d_Gaussian] only coded for dimensionality 1\n");
        return(my_NAN);
    }

    M_x=(double*)calloc(n*n, sizeof(double));
    // M_y=(double*)calloc(n*n, sizeof(double));
    nb_errors_local=0;
    last_npts_eff_local = npts_x;
    
    for (i=0; i<n; i++)
    {   M_x[i+n*i] = gsl_stats_variance(x+i*npts_x, 1, npts_x);
        for (j=i+1; j<n; j++)
        {   M_x[i+n*j] = gsl_stats_covariance(x+i*npts_x, 1, x+j*npts_x, 1, npts_x);
            M_x[j+n*i] = M_x[i+n*j];   // symetrical matrix
        }
    }  
    det_x = determinant(M_x, n);
    det_y = gsl_stats_variance(y, 1, npts_y);
    m_x   = gsl_stats_mean(x, 1, npts_x);
    m_y   = gsl_stats_mean(y, 1, npts_y);

    if (!(det_x>0) || !(det_y>0))
    {   printf("[compute_relative_entropy_nd_Gaussian] negative determinant : %f %f\n", det_x, det_y);
        return(my_NAN);
    }
    // https://en.wikipedia.org/wiki/Multivariate_normal_distribution
    KLdiv = (double)1/2.*( det_x/det_y + (m_x-m_y)*(m_x-m_y)/det_y - n + log(fabs(det_y/det_x)) );

    free(M_x);

    if (method==1) return(KLdiv);
    H     =  (double)n/2.*(1. + log(2.*M_PI)) + 1./2.*log(det_x);
    
	return(KLdiv+H);    // 2026-12-31: changed - into +
} /* end of function "compute_relative_entropy_1d_ann" **********************************/



/****************************************************************************************/
/* computes relative entropy, using Gaussian statistics assumption                      */
/*                                                                                      */
/* this version is for n-dimentional systems                                            */
/*                                                                                      */
/* this version does not support embedding per se, but can be used by a wrapper which   */
/* embedds the data (the function "compute_entropy_Gaussian()" being exactly this)      */
/*                                                                                      */
/* x,y    contain all the data, which is of size n*nx                                   */
/* nx,ny  are the number of points in time                                              */
/* n      is the dimensionality                                                         */
/* method is an integer to choose between cross entropy (0) or relative entropy (1)     */
/*                                                                                      */
/* data is ordered like this :                                                          */
/* x1(t=0)...x1(t=nx-1) x2(t=0) ... x2(t=nx-1) ... xn(t=0) ... xn(t=nx-1)               */
/*                                                                                      */
/* 2025-02-17, new function, working for n=1 only                                       */
/* 2026-12-31, now for any dimension n (Cholesky decomposition)                         */
/****************************************************************************************/
double compute_relative_entropy_nd_Gaussian(double *x, int npts_x, double *y, int npts_y, int n, int method)
{	register int i,j;
	double tr=0.0, d2=0.0, logdet_x=0.0, logdet_y=0.0, c, h=my_NAN;
	gsl_matrix *Sx = gsl_matrix_alloc(n, n), *Sy = gsl_matrix_alloc(n, n), *A = gsl_matrix_alloc(n, n);
	gsl_vector *d  = gsl_vector_alloc(n);
	gsl_error_handler_t *old_handler = gsl_set_error_handler_off(); // a failed Cholesky must not abort the program
	int err;

    nb_errors_local=0;
    last_npts_eff_local = npts_x;

    for (i=0; i<n; i++)
    {   gsl_vector_set(d, i, gsl_stats_mean(x+i*npts_x, 1, npts_x) - gsl_stats_mean(y+i*npts_y, 1, npts_y));
        for (j=i; j<n; j++)
        {   c = gsl_stats_covariance(x+i*npts_x, 1, x+j*npts_x, 1, npts_x);
            gsl_matrix_set(Sx, i, j, c);    gsl_matrix_set(Sx, j, i, c);
            c = gsl_stats_covariance(y+i*npts_y, 1, y+j*npts_y, 1, npts_y);
            gsl_matrix_set(Sy, i, j, c);    gsl_matrix_set(Sy, j, i, c);
        }  
    }
    gsl_matrix_memcpy(A, Sx);               // Sx is needed below, and Cholesky works in-place

    err = gsl_linalg_cholesky_decomp1(Sy);                  // Sy = L_y L_y^T
    if (method==1) err |= gsl_linalg_cholesky_decomp1(A);   // Sx = L_x L_x^T (cross entropy does not need it)
    if (err)
    {   printf("[compute_relative_entropy_nd_Gaussian] covariance matrix is not positive definite\n");
        nb_errors_local = npts_x;
    }
    else
    {   for (i=0; i<n; i++)
        {   logdet_y += 2.*log(gsl_matrix_get(Sy, i, i));
            if (method==1) logdet_x += 2.*log(gsl_matrix_get(A, i, i));
        }
        // d^T Sy^{-1} d = |L_y^{-1} d|^2 :
        gsl_blas_dtrsv(CblasLower, CblasNoTrans, CblasNonUnit, Sy, d);
        gsl_blas_ddot(d, d, &d2);
        // tr(Sy^{-1} Sx) = tr(L_y^{-1} Sx L_y^{-T}) :
        gsl_blas_dtrsm(CblasLeft,  CblasLower, CblasNoTrans, CblasNonUnit, 1.0, Sy, Sx);
        gsl_blas_dtrsm(CblasRight, CblasLower, CblasTrans,   CblasNonUnit, 1.0, Sy, Sx);
        for (i=0; i<n; i++) tr += gsl_matrix_get(Sx, i, i);

        if (method==1)  h = 0.5*(tr + d2 - n + logdet_y - logdet_x);            // KL divergence D(x||y)
        else            h = 0.5*(n*log(2.*M_PI) + logdet_y + tr + d2);          // cross entropy H(x||y) = D(x||y) + H(x)
    }

    gsl_matrix_free(Sx);    gsl_matrix_free(Sy);    gsl_matrix_free(A);     gsl_vector_free(d);
    gsl_set_error_handler(old_handler);
    return(h);
} /* end of function "compute_relative_entropy_nd_Gaussian" *****************************/




/****************************************************************************************/
/* computes mutual information, for Gaussian statistics data						    */
/*                                                                                      */
/* this version is for (m+p)-dimentional systems							    		*/
/* and computes information redundency of 2 variables of dimension m and p		    	*/
/*																			            */
/* x     contains all the data, which is of size (m+p)*nx, (possibly huge)				*/
/* npts  is the number of points in time				    					        */
/* mx    is the dimensionality of the first variable,                                   */
/* my    is the dimensionality of the second variable                               	*/
/*																			            */
/* data is ordered like this (in case of mx and my from some embedding):                */
/* x1(t=0)...x1(t=nx-1) x2(t=0) ... x2(t=nx-1) ... xn(t=0) ... xn(t=nx-1)				*/
/* components of first variables are first, and then are components of second variable	*/
/*																			            */
/* mx and my can also be simply the dimensionality of x and y (no embedding)            */
/* or the product of initial dimensionality by embedding dimension                      */
/* For embedding, please use a wrapper                                                  */
/*																			            */
/* 2022-10-10 : new function                                                            */
/****************************************************************************************/
double compute_mutual_information_direct_Gaussian(double *x, int npts, int mx, int my)
{	register int i,j, m=mx+my;
	double h=my_NAN;
	double *Mx, *My, *M, detx, dety, det;
    
    Mx=(double*)calloc(mx*mx, sizeof(double));
    My=(double*)calloc(my*my, sizeof(double));
    M =(double*)calloc(m*m,   sizeof(double));
    nb_errors_local=0;
    
    for (i=0; i<m; i++)
    for (j=i; j<m; j++)
    {   M[i + m*j] = gsl_stats_covariance(x+i*npts, 1, x+j*npts, 1, npts);
        if (j>i)        // symetrical matrix
        {   M[j + m*i] = M[i + m*j];
        }
    }
    
    for (i=0; i<mx; i++) memcpy(Mx+i*mx, M+i*m, mx*sizeof(double));
    for (i=0; i<my; i++) memcpy(My+i*my, M+mx*m + mx + i*m, my*sizeof(double));

    detx = determinant(Mx, mx);
    dety = determinant(My, my);
    det  = determinant(M,  m);

    if (det>0.0) h = 1./2.*log(detx*dety/det);
    
	last_npts_eff_local = npts;
	free(Mx); free(My); free(M);
	return(h);
} /* end of function "compute_mutual_information_direct_Gaussian" *************************************/



/***************************************************************************************
 * computes partial mutual information, as defined by Frenzel and Pompe
 * for Gaussian statistics data			
 * this version is for (m+p+q)-dimensional systems	 
 *
 * (ordering of data is a bit strange, please use the wrapper instead)							
 *
 * I(X,Y|Z) = part of the MI I(X,Y) which is not in Z
 *
 * x      contains all the data, which is of size (m+p+q)*nx, that is, huge
 * npts   is the number of points in time	
 * mx     is the dimension of x (can be the nb of point in the past)
 * my     is the dimension of y
 * mz     is the dimension of z, the conditioning variable
 *
 * data in x is ordered like this :										
 * x1(t=1)...x1(t=nx-1) x2(t=0) ... x2(t=nx-2) ... xn(t=0) ... xn(t=nx-2)
 * components of X are first, and then are components of conditioning variable Z,
 * and then are components of second variable Y                                         
 * If considering time embedding, dimensions are from future to past (causal)
 *
 * 2021-12-14 : correction for ANN counting implemented, and checked OK
 ***************************************************************************************/
double compute_partial_MI_engine_Gaussian(double *x, int npts, int mx, int my, int mz)
{	register int i,j, m=mx+my+mz;
	double h=my_NAN;
	double *Mxz, *Mzy, *Mz, *M, detxz, detzy, detz, det;
    
    Mxz=(double*)calloc((mx+mz)*(mx+mz), sizeof(double));
    Mzy=(double*)calloc((mz+my)*(mz+my), sizeof(double));
    Mz =(double*)calloc( mz*mz,          sizeof(double));
    M  =(double*)calloc( m*m,            sizeof(double));
    nb_errors_local=0;
    
    for (i=0; i<m; i++)
    for (j=i; j<m; j++)
    {   M[i + m*j] = gsl_stats_covariance(x+i*npts, 1, x+j*npts, 1, npts);
        if (j>i)        // symetrical matrix
        {   M[j + m*i] = M[i + m*j];
        }
    }
    
    for (i=0; i<(mx+mz); i++) memcpy(Mxz+i*(mx+mz), M+i*m, (mx+mz)*sizeof(double));
    for (i=0; i<(mz+my); i++) memcpy(Mzy+i*(mz+my), M+mx*m + mx + i*m, (mz+my)*sizeof(double));
    for (i=0; i<mz;      i++) memcpy(Mz +i*(mz),    M+mx*m + mx + i*m, (mz)*sizeof(double));

    detxz = determinant(Mxz, mx+mz);
    detzy = determinant(Mzy, mz+my);
    detz  = determinant(Mz,  mz);
    det   = determinant(M,  m);
    
    if ((det>0.0) && (detz>0.0)) h = 1./2.*(log(detxz*detzy)-log(detz*det));
    
	last_npts_eff_local = npts;
	free(Mxz); free(Mzy); free(Mz); free(M);
	return(h);
} /* end of function "compute_mutual_information_direct_Gaussian" *************************************/



