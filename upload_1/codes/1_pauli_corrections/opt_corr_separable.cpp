// opt_corr_separable.cpp
// ------------------------------------------------------------------------------------------------------------
// Compile:  g++ -O2 -std=c++14 -I/path/to/QIClib/include opt_corr_separable.cpp -o opt_sep -larmadillo -lnlopt
// ------------------------------------------------------------------------------------------------------------
#include <iostream>
#include <armadillo>
#include <nlopt.hpp>
#include <QIClib>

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

// branch[s](i) = Tr_{1234}( M_s U (sigma_i x |+><+|^4) U^dag M_s^dag ),  s = 8*s1+4*s2+2*s3+s4, i = 0,1,2 for x,y,z
// This is the part of Eq. (6) that does NOT depend on the corrective unitary.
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

	// Hamiltonian and evolution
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
	for (int i = 0; i < 3; i++)
		rho_o[i] = u_total*tensor(paulis[i], plus4)*u_total.t();

	auto lam = [&](int k) { return (k <= n_unsharp) ? lambda : 1.0; };   // qubit k = 1..4
	field<cx_mat> branch(16, 3);
	for (int s1 = 0; s1 < 2; ++s1)
	for (int s2 = 0; s2 < 2; ++s2)
	for (int s3 = 0; s3 < 2; ++s3)
	for (int s4 = 0; s4 < 2; ++s4)
	{
		// adaptive angles of Eq. (11): eta1 = 0, eta2 = -theta2(-1)^s1, eta3 = -theta3(-1)^s2, eta4 = -theta4(-1)^(s1+s3)
		// with theta2 = gamma (first Rx), theta3 = beta, theta4 = alpha (last Rx)
		cx_mat projector = tensor(proj(lam(1), 0.0).slice(s1),
		                          proj(lam(2), (-gamma)*pow(-1, s1)).slice(s2),
		                          proj(lam(3), (-beta)*pow(-1, s2)).slice(s3),
		                          proj(lam(4), (-alpha)*pow(-1, s1 + s3)).slice(s4),
		                          Id);
		int s = 8*s1 + 4*s2 + 2*s3 + s4;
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

	// ---- gate: set ONCE here (rot_unit = e^{-i delta} Rx(alpha) Rz(beta) Rx(gamma)) ----
	string label = "I";
	// double alpha = M_PI/2.0, beta = M_PI/2.0, gamma = M_PI/2.0, delta = M_PI/2.0;          // H gate
	// double alpha = 0.0, beta = M_PI/2.0, gamma = 0.0, delta = 0.0;			//phase gate
	// double alpha = 0.0, beta = M_PI/4.0, gamma = 0.0, delta = 0.0;			// T gate
	double alpha = 0.0, beta = 0.0, gamma = 0.0, delta = 0.0;			// identity

	// H gate:     alpha = beta = gamma = delta = M_PI/2.0
	// Rz(pi/2):   alpha = 0, beta = M_PI/2.0, gamma = 0 		phase gate
	// T gate:   alpha = 0, beta = M_PI/4.0, gamma = 0
	// identity:   alpha = beta = gamma = 0
	double lambda = 1.0; int n_unsharp = 0;

	cx_mat D = rot_unit(alpha, beta, gamma, delta);
	cx_mat target[3];
	for (int i = 0; i < 3; i++) target[i] = D*paulis[i]*D.t();

	cx_mat Pauli[2][2];                                       // Pauli[x][z] = sigma_x^x sigma_z^z, as in Eq. (7)
	for (int x = 0; x < 2; x++)
		for (int z = 0; z < 2; z++)
			Pauli[x][z] = powmat(sigmax, x)*powmat(sigmaz, z);

	ofstream out("opt_corr_sep_" + label + ".dat");
	// out << "# alpha  F_affine  F_outcomewise  affine(c1..c5 d1..d5)  outcome-wise table x z for s=0000..1111\n";

	for (int ia = 0; ia <= 600; ia++)
	{
		double alpha_int = ia*0.01;
		field<cx_mat> branch = branch_outputs(alpha_int, lambda, n_unsharp, alpha, beta, gamma);

		// table of branch values: g[s][x][z] = sum_i Tr( D sigma_i D^dag P branch_s(sigma_i) P^dag )
		double g[16][2][2];
		for (int s = 0; s < 16; s++)
			for (int x = 0; x < 2; x++)
				for (int z = 0; z < 2; z++)
				{
					double val = 0.0;
					for (int i = 0; i < 3; i++)
						val += real(trace(target[i]*Pauli[x][z]*branch(s, i)*Pauli[x][z].t()));
					g[s][x][z] = val;
				}

		// (a) outcome-wise optimum (Referee): best Pauli for each outcome independently, 16 x 4 values
		double sum_ow = 0.0; int best_x[16], best_z[16];
		for (int s = 0; s < 16; s++)
		{
			double m = -1e9;
			for (int x = 0; x < 2; x++)
				for (int z = 0; z < 2; z++)
					if (g[s][x][z] > m) { m = g[s][x][z]; best_x[s] = x; best_z[s] = z; }
			sum_ow += m;
		}
		double F_ow = 0.5 + sum_ow/12.0;

		// (b) affine optimum (Eq. (7)): same 2^10 rules and loop order as opt_corr.cpp,
		//     but each rule is now 16 table look-ups instead of 3 full channel evaluations
		double F_aff = -1.0; int best_cd[10] = {0};
		for (int c = 0; c < 32; c++)
			for (int d = 0; d < 32; d++)
			{
				int c1 = (c >> 4) & 1, c2 = (c >> 3) & 1, c3 = (c >> 2) & 1, c4 = (c >> 1) & 1, c5 = c & 1;
				int d1 = (d >> 4) & 1, d2 = (d >> 3) & 1, d3 = (d >> 2) & 1, d4 = (d >> 1) & 1, d5 = d & 1;
				double sum = 0.0;
				for (int s = 0; s < 16; s++)
				{
					int s1 = (s >> 3) & 1, s2 = (s >> 2) & 1, s3 = (s >> 1) & 1, s4 = s & 1;
					int x = (c1*s1 + c2*s2 + c3*s3 + c4*s4 + c5) % 2;
					int z = (d1*s1 + d2*s2 + d3*s3 + d4*s4 + d5) % 2;
					sum += g[s][x][z];
				}
				double F = 0.5 + sum/12.0;
				if (F > F_aff)
				{
					F_aff = F;
					int tmp[10] = {c1, c2, c3, c4, c5, d1, d2, d3, d4, d5};
					for (int k = 0; k < 10; k++) best_cd[k] = tmp[k];
				}
			}

		out << alpha_int << "\t" << F_aff << "\t" << F_ow << "\t";
		for (int k = 0; k < 10; k++) out << best_cd[k];
		out << "\t";
		for (int s = 0; s < 16; s++) out << best_x[s] << best_z[s] << " ";
		out << "\n";
		if (ia % 50 == 0)
			cout << alpha_int << "\t F_affine = " << F_aff << "\t F_outcomewise = " << F_ow << endl;
	}
	out.close();
	return 0;
}
