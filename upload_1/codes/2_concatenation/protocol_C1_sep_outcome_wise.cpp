#include <iostream>
#include <fstream>                                    
#include <armadillo>
#include <nlopt.hpp>
#include</Users/debkanta/QIClib-1.0.3/include/QIClib>

using namespace std;
using namespace arma;
using namespace qic;

const complex<double> I_C(0.0, 1.0);

cx_cube proj(double lambda, double eta)
{
	vec zero = {1, 0};
	vec one  = {0, 1};
	cx_vec zero_eta = (1.0/sqrt(2.0))*(1.0 + I_C*0.0)*(zero + exp(I_C*eta)*one);
	cx_vec one_eta  = (1.0/sqrt(2.0))*(1.0 + I_C*0.0)*(zero - exp(I_C*eta)*one);
	cx_mat Id = (1.0 + I_C*0.0)*eye(2, 2);
	cx_cube proj_meas(2, 2, 2);
	proj_meas.slice(0) = sqrtmat(lambda*tensor(zero_eta, trans(zero_eta)) + 0.5*(1.0 - lambda)*Id);
	proj_meas.slice(1) = sqrtmat(lambda*tensor(one_eta,  trans(one_eta))  + 0.5*(1.0 - lambda)*Id);
	return proj_meas;
}

cx_mat rot_unit(double alpha, double beta, double gamma, double delta)
{
	mat sigmax = {{0, 1}, {1, 0}};
	mat sigmaz = {{1, 0}, {0, -1}};
	return exp(-I_C*delta)*expmat(-I_C*0.5*alpha*sigmax)*expmat(-I_C*0.5*beta*sigmaz)*expmat(-I_C*0.5*gamma*sigmax);
}

field<cx_mat> branch_outputs(double alpha_int, double lambda, int n_unsharp,
          					 double alpha, double beta, double gamma, double time = M_PI)          
{
	const int N_qubit = 5;                                                                       
	cx_mat sigmax = {{0, (1.0 + I_C*0.0)}, {(1.0 + I_C*0.0), 0}};
	cx_mat sigmay = {{0, -I_C}, {I_C, 0}};
	cx_mat sigmaz = {{(1.0 + I_C*0.0), 0}, {0, -(1.0 + I_C*0.0)}};
	cx_mat Id = (1.0 + I_C*0.0)*eye(2, 2);
	vec zero = {1, 0}; vec one = {0, 1};
	cx_vec zerox = (1.0/sqrt(2.0))*(1.0 + I_C*0.0)*(zero + one);

	// Hamiltonian and evolution (identical to opt_corr.cpp)
	cx_mat H_total(pow(2, N_qubit), pow(2, N_qubit), fill::zeros);
	for (int u = 0; u < N_qubit - 1; u++)
		for (int v = 0; v < N_qubit - 1 - u; v++)
		{
			int w = N_qubit - 2 - v - u;
			H_total += tensor((1.0 + I_C*0.0)*eye(pow(2, u), pow(2, u)),
			                  (pow(v + 1, -alpha_int)*tensor(0.5*(Id - sigmaz), eye(pow(2, v), pow(2, v)), 0.5*(Id - sigmaz))),
			                  (1.0 + I_C*0.0)*eye(pow(2, w), pow(2, w)));
		}
	vec eigval; cx_mat eigvec;
	eig_sym(eigval, eigvec, H_total);
	cx_mat u_total = eigvec*diagmat(exp(-I_C*time*eigval))*eigvec.t();

	cx_mat plus4 = tensor_pow(zerox, N_qubit - 1)*(tensor_pow(zerox, N_qubit - 1).t());       
	cx_mat paulis[3] = {sigmax, sigmay, sigmaz};
	cx_mat rho_o[3];
	for (int i = 0; i < 3; i++)	rho_o[i] = u_total*tensor(paulis[i], plus4)*u_total.t();    

	double lam = 1.0;
	field<cx_mat> branch(pow(2,4), 3);                                                          
	for (int s1 = 0; s1 < 2; ++s1)
	for (int s2 = 0; s2 < 2; ++s2)
	for (int s3 = 0; s3 < 2; ++s3)
	for (int s4 = 0; s4 < 2; ++s4)                                                               
	{
		
		cx_mat projector = tensor(proj(lam, 0.0).slice(s1),
		                          proj(lam, (-gamma)*pow(-1, s1)).slice(s2),
		                          proj(lam, (-beta)*pow(-1, s2)).slice(s3),
		                          proj(lam, (-alpha)*pow(-1, s1 + s3)).slice(s4),
		                          Id);
		int s = pow(2,3)*s1 + pow(2,2)*s2 + pow(2,1)*s3 + pow(2,0)*s4;                            
		for (int i = 0; i < 3; i++)
			branch(s, i) = TrX(projector*rho_o[i]*projector.t(), {1, 2, 3, 4});                 
	}
	return branch;
}

int main()
{
	cx_mat sigmax = {{0, (1.0 + I_C*0.0)}, {(1.0 + I_C*0.0), 0}};
	cx_mat sigmay = {{0, -I_C}, {I_C, 0}};
	cx_mat sigmaz = {{(1.0 + I_C*0.0), 0}, {0, -(1.0 + I_C*0.0)}};
	cx_mat Id = (1.0 + I_C*0.0)*eye(2, 2);
	cx_mat paulis[3] = {sigmax, sigmay, sigmaz};

	double alpha1 = M_PI/2.0, beta1 = M_PI/2.0, gamma1 = M_PI/2.0, delta1= M_PI/2.0;          // H gate
	// double alpha = 0.0, beta = M_PI/2.0, gamma = 0.0, delta = 0.0;			//phase gate
	double alpha2 = 0.0, beta2 = M_PI/4.0, gamma2= 0.0, delta2 = 0.0;			// T gate
	// double alpha = 0.0, beta = 0.0, gamma = 0.0, delta = 0.0;			// identity

	double lambda = 1.0; int n_unsharp = 0;

	cx_mat D = rot_unit(alpha2, beta2, gamma2, delta2)*rot_unit(alpha1, beta1, gamma1, delta1);
	cx_mat target[3];
	for (int i = 0; i < 3; i++) target[i] = D*paulis[i]*D.t();

	cx_mat D1 = rot_unit(alpha1, beta1, gamma1, delta1), D2 = rot_unit(alpha2, beta2, gamma2, delta2);
	cx_mat target1[3], target2[3];
	for (int i = 0; i < 3; i++) { target1[i] = D1*paulis[i]*D1.t(); target2[i] = D2*paulis[i]*D2.t(); }

	cx_mat Pauli[2][2];                              
	for (int x = 0; x < 2; x++)
		for (int z = 0; z < 2; z++)
			Pauli[x][z] = powmat(sigmax, x)*powmat(sigmaz, z);

	ofstream out("opt_corr_sep_C1_HT_check.dat");

	for (int ia = 0; ia <= 300; ia++)
	{
		double alpha_int = ia*0.02;

		
		field<cx_mat> branch1 = branch_outputs(alpha_int, lambda, n_unsharp, alpha1, beta1, gamma1);   
		field<cx_mat> branch2 = branch_outputs(alpha_int, lambda, n_unsharp, alpha2, beta2, gamma2);   

		
		int bx1[16], bz1[16], bx2[16], bz2[16];
		for (int s = 0; s < 16; s++)
		{
			double m1 = -1e9, m2 = -1e9;
			for (int x = 0; x < 2; x++)
				for (int z = 0; z < 2; z++)
				{
					double g1 = 0.0, g2 = 0.0;
					for (int i = 0; i < 3; i++)
					{
						g1 += real(trace(target1[i]*Pauli[x][z]*branch1(s, i)*Pauli[x][z].t()));
						g2 += real(trace(target2[i]*Pauli[x][z]*branch2(s, i)*Pauli[x][z].t()));
					}
					if (g1 > m1 + 1e-10) { m1 = g1; bx1[s] = x; bz1[s] = z; }   
					if (g2 > m2 + 1e-10) { m2 = g2; bx2[s] = x; bz2[s] = z; }
				}
		}

		cx_mat L1[3], L2[3];
		for (int i = 0; i < 3; i++)
		{
			L1[i] = zeros<cx_mat>(2, 2); L2[i] = zeros<cx_mat>(2, 2);
			for (int s = 0; s < 16; s++)
			{
				L1[i] += Pauli[bx1[s]][bz1[s]]*branch1(s, i)*Pauli[bx1[s]][bz1[s]].t();
				L2[i] += Pauli[bx2[s]][bz2[s]]*branch2(s, i)*Pauli[bx2[s]][bz2[s]].t();
			}
		}

		
		double sum = 0.0;
		for (int i = 0; i < 3; i++)
		{
			cx_mat LC1 = zeros<cx_mat>(2, 2);
			for (int j = 0; j < 3; j++)
				LC1 += 0.5*trace(paulis[j]*L1[i])*L2[j];
			sum += real(trace(target[i]*LC1));                                                    
		}
		double F_C1 = 0.5 + sum/12.0;
		out << alpha_int << "\t" << F_C1 << endl;                                                
	}
	out.close();
	return 0;
}
