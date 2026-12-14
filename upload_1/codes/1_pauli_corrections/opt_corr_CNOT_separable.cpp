// opt_corr_CNOT_separable.cpp
// ---------------------------------------------------------------------------
// Compile:  g++ -O2 -std=c++14 -I/path/to/QIClib/include opt_corr_CNOT_separable.cpp -o opt_cnot -larmadillo -lnlopt
// ---------------------------------------------------------------------------
#include <iostream>
#include <armadillo>
#include <nlopt.hpp>
#include <QIClib>

using namespace std;
using namespace arma;
using namespace qic;

// ---- global objects used by the functions ----
const complex<double> i(0.0, 1.0);
const cx_mat I = (1.0 + i*0.0)*eye(2, 2);
const cx_mat sigmax = {{0, (1.0 + i*0.0)}, {(1.0 + i*0.0), 0}};
const cx_mat sigmaz = {{(1.0 + i*0.0), 0}, {0, -(1.0 + i*0.0)}};
const vec zero = {1, 0};
const vec one  = {0, 1};
const cx_vec zerox = (1.0/sqrt(2.0))*(1.0 + i*0.0)*(zero + one);

cx_cube proj(double lambda, double eta)
{
	cx_vec zero_eta = (1.0/sqrt(2.0))*(1.0 + i*0.0)*(zero + exp(i*eta)*one);
	cx_vec one_eta  = (1.0/sqrt(2.0))*(1.0 + i*0.0)*(zero - exp(i*eta)*one);
	cx_cube proj_meas(2, 2, 2);
	proj_meas.slice(0) = sqrtmat(lambda*tensor(zero_eta, trans(zero_eta)) + 0.5*(1.0 - lambda)*I);
	proj_meas.slice(1) = sqrtmat(lambda*tensor(one_eta,  trans(one_eta))  + 0.5*(1.0 - lambda)*I);
	return proj_meas;
}

// Heisenberg-Weyl basis B_pq = omega^{-pq/2} Z^p X^q, slice d*p+q 
cx_cube HW_basis(int d)
{
	cx_mat Z_HW(d, d, fill::zeros);
	cx_mat X_HW(d, d, fill::zeros);
	complex<double> omega = exp(i*2.0*(M_PI/d));
	cx_vec dia(d);
	cx_vec up_dia(d - 1);
	for (int k = 0; k < d; ++k)
	{
		dia(k) = pow(omega, k);
		if (k != d - 1) up_dia(k) = 1.0;
	}
	Z_HW.diag() = dia;
	X_HW.diag(1) = up_dia;
	X_HW(d - 1, 0) = 1.0;
	cx_cube Ubasis(d, d, d*d);
	for (int p = 0; p < d; ++p)
		for (int q = 0; q < d; ++q)
			Ubasis.slice(d*p + q) = pow(omega, -(p*q)/2.0)*powmat(Z_HW, p)*powmat(X_HW, q);
	return Ubasis;
}

// entangling unitary of channel_epsilon (t = pi/J), with alpha as a double
cx_mat entangling_unitary(double alpha)
{
	cx_mat Uint = {{1.0, 0, 0, 0}, {0, 1.0, 0, 0}, {0, 0, 1.0, 0}, {0, 0, 0, -1.0}};   // CZ: U12, U23
	cx_mat U24 = expmat(-i*(M_PI/4.0)*(tensor(I, I, I) - tensor(sigmaz, I, I) - tensor(I, I, sigmaz) + tensor(sigmaz, I, sigmaz)));
	cx_mat S24 = (tensor(tensor(zero, trans(zero)), I, I) + tensor(tensor(one, trans(one)), I, sigmax))
	           * (tensor(I, I, tensor(zero, trans(zero))) + tensor(sigmax, I, tensor(one, trans(one))))
	           * (tensor(tensor(zero, trans(zero)), I, I) + tensor(tensor(one, trans(one)), I, sigmax));   // SWAP(2,4)
	cx_mat U34 = expmat(-i*(M_PI/4.0)*(1.0/pow(sqrt(2.0), alpha))*(tensor(I, I) - tensor(sigmaz, I) - tensor(I, sigmaz) + tensor(sigmaz, sigmaz)));
	cx_mat U14 = expmat(-i*(M_PI/4.0)*(1.0/pow(sqrt(2.0), alpha))*(tensor(I, I, I, I) - tensor(sigmaz, I, I, I) - tensor(I, I, I, sigmaz) + tensor(sigmaz, I, I, sigmaz)));
	cx_mat U13 = expmat(-i*(M_PI/4.0)*(1.0/pow(2.0, alpha))*(tensor(I, I, I) - tensor(sigmaz, I, I) - tensor(I, I, sigmaz) + tensor(sigmaz, I, sigmaz)));
	return tensor(Uint, I, I)*tensor(I, Uint, I)*tensor(I, U24)*tensor(U13, I)*tensor(I, I, U34)*U14*tensor(I, S24);
}

// channel with the FIXED pMBQC correction (used only for the direct check)
cx_mat channel_epsilon(const cx_mat& rho_in, double alpha, double lambda = 1.0)
{
	cx_mat unitary = entangling_unitary(alpha);
	cx_mat rho_total = tensor(rho_in, tensor_pow(zerox, 2)*(tensor_pow(zerox, 2).t()));
	cx_mat rho_o = unitary*rho_total*(unitary.t());
	cx_mat rho_output(4, 4, fill::zeros);
	for (int s1 = 0; s1 < 2; ++s1)
		for (int s2 = 0; s2 < 2; ++s2)
		{
			cx_mat corrunit = tensor(powmat(sigmaz, s1)*powmat(sigmax, s2), powmat(sigmaz, s1));
			cx_mat projector = tensor(proj(lambda, 0).slice(s1), proj(lambda, 0).slice(s2), I, I);
			cx_mat rho = TrX(projector*rho_o*(projector.t()), {1, 2});
			rho_output = rho_output + (corrunit*rho*trans(corrunit));
		}
	return rho_output;
}

// branch(s, k) = Tr_12( Pi_s U (B_k x |+><+|^2) U^dag Pi_s^dag ),  s = 2*s1 + s2,  k = 0..15
// This is the part of the channel that does NOT depend on the correction.
field<cx_mat> branch_outputs(double alpha, const cx_cube& B, double lambda = 1.0)
{
	cx_mat unitary = entangling_unitary(alpha);
	cx_mat plus2 = tensor_pow(zerox, 2)*(tensor_pow(zerox, 2).t());
	field<cx_mat> branch(4, 16);
	for (int s1 = 0; s1 < 2; ++s1)
		for (int s2 = 0; s2 < 2; ++s2)
		{
			cx_mat projector = tensor(proj(lambda, 0).slice(s1), proj(lambda, 0).slice(s2), I, I);
			cx_mat M = projector*unitary;
			for (int k = 0; k < 16; k++)
				branch(2*s1 + s2, k) = TrX(M*tensor(B.slice(k), plus2)*M.t(), {1, 2});
		}
	return branch;
}

int main()
{
	cx_cube B = HW_basis(4);
	cx_mat D = tensor(I, tensor(zero, trans(zero))) + tensor(sigmax, tensor(one, trans(one)));   // CNOT, (target, control)

	cx_mat target[16];
	for (int k = 0; k < 16; k++) target[k] = D*B.slice(k).t()*D.t();       // D B_k^dag D^dag, Eq. (17)

	// 16 two-qubit Pauli corrections on (qubit 3, qubit 4): (sx^x3 sz^z3) x (sx^x4 sz^z4), index p = 8*x3+4*z3+2*x4+z4
	cx_mat Pauli[16];
	for (int p = 0; p < 16; p++)
	{
		int x3 = (p >> 3) & 1, z3 = (p >> 2) & 1, x4 = (p >> 1) & 1, z4 = p & 1;
		Pauli[p] = tensor(powmat(sigmax, x3)*powmat(sigmaz, z3), powmat(sigmax, x4)*powmat(sigmaz, z4));
	}

	ofstream out("opt_corr_sep_CNOT.dat");
	// out << "# alpha  F_pMBQC  F_affine  F_outcomewise  affine(x3:c0c1c2 z3:c0c1c2 x4:c0c1c2 z4:c0c1c2)  outcome-wise Pauli (x3z3x4z4) for s1s2=00,01,10,11\n";

	for (int ia = 0; ia <= 1200; ia++)
	{
		double alpha = ia*0.01;
		field<cx_mat> branch = branch_outputs(alpha, B);

		// table g[s][p] = sum_k Tr( D B_k^dag D^dag  P branch_s(B_k) P^dag )
		double g[4][16];
		for (int s = 0; s < 4; s++)
			for (int p = 0; p < 16; p++)
			{
				complex<double> val = 0.0;
				for (int k = 0; k < 16; k++)
					val += trace(target[k]*Pauli[p]*branch(s, k)*Pauli[p].t());
				g[s][p] = real(val);
			}
		auto fid = [](double sum) { return 0.2 + sum/80.0; };            // Eq. (17)

		// (a) fixed pMBQC correction: sz^(3)s1 sx^(3)s2 sz^(4)s1  ->  x3 = s2, z3 = s1, x4 = 0, z4 = s1
		double sum_pm = 0.0;
		for (int s1 = 0; s1 < 2; s1++)
			for (int s2 = 0; s2 < 2; s2++)
				sum_pm += g[2*s1 + s2][8*s2 + 4*s1 + 0 + s1];
		double F_pm = fid(sum_pm);

		// (b) outcome-wise optimum: best of 16 Paulis for each of the 4 outcomes
		double sum_ow = 0.0; int best_p[4];
		for (int s = 0; s < 4; s++)
		{
			double m = -1e9;
			for (int p = 0; p < 16; p++) if (g[s][p] > m) { m = g[s][p]; best_p[s] = p; }
			sum_ow += m;
		}
		double F_ow = fid(sum_ow);

		// (c) affine optimum: each of x3, z3, x4, z4 = c0 + c1 s1 + c2 s2 (mod 2); 8^4 = 4096 rules
		double F_aff = -1.0; int best_rule[4] = {0, 0, 0, 0};
		for (int r = 0; r < 4096; r++)
		{
			int code[4] = {(r >> 9) & 7, (r >> 6) & 7, (r >> 3) & 7, r & 7};   // each: bits c0 c1 c2
			double sum = 0.0;
			for (int s1 = 0; s1 < 2; s1++)
				for (int s2 = 0; s2 < 2; s2++)
				{
					int e[4];
					for (int q = 0; q < 4; q++)
						e[q] = (((code[q] >> 2) & 1) + ((code[q] >> 1) & 1)*s1 + (code[q] & 1)*s2) % 2;
					sum += g[2*s1 + s2][8*e[0] + 4*e[1] + 2*e[2] + e[3]];
				}
			if (fid(sum) > F_aff) { F_aff = fid(sum); for (int q = 0; q < 4; q++) best_rule[q] = code[q]; }
		}

		out << alpha << "\t" << F_pm << "\t" << F_aff << "\t" << F_ow << "\t";
		for (int q = 0; q < 4; q++) out << ((best_rule[q] >> 2) & 1) << ((best_rule[q] >> 1) & 1) << (best_rule[q] & 1) << " ";
		out << "\t";
		for (int s = 0; s < 4; s++) out << ((best_p[s] >> 3) & 1) << ((best_p[s] >> 2) & 1) << ((best_p[s] >> 1) & 1) << (best_p[s] & 1) << " ";
		out << "\n";

		if (ia % 100 == 0)
		{
			complex<double> sum_d = 0.0;
			for (int k = 0; k < 16; k++)
				sum_d += trace(target[k]*channel_epsilon(B.slice(k), alpha));
			cout << "alpha = " << alpha << "\t F_pMBQC(table) = " << F_pm << "\t F_pMBQC(direct) = " << real(0.2 + sum_d/80.0)
			     << "\t F_affine = " << F_aff << "\t F_outcomewise = " << F_ow << endl;
		}
	}
	out.close();
	return 0;
}
