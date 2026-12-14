// protocol_C2_sep_fixed.cpp
// ---------------------------------------------------------------------------
// Compile:  g++ -O2 -std=c++14 protocol_C2_sep_fixed.cpp -o c2_fixed -larmadillo
// ---------------------------------------------------------------------------
#include <iostream>
#include <fstream>
#include <vector>
#include <armadillo>

using namespace std;
using namespace arma;

const complex<double> I_C(0.0, 1.0);
cx_mat SX = {{0.0 + 0.0*I_C, 1.0 + 0.0*I_C}, {1.0 + 0.0*I_C, 0.0 + 0.0*I_C}};
cx_mat SY = {{0, -I_C}, {I_C, 0}};
cx_mat SZ = {{1.0 + 0.0*I_C, 0.0 + 0.0*I_C}, {0.0 + 0.0*I_C, -1.0 + 0.0*I_C}};

struct Gate { double alpha, beta, gamma, delta; };   // rot_unit = e^{-i delta} Rx(alpha) Rz(beta) Rx(gamma)

cx_mat rot_unit(const Gate& G)
{
	return exp(-I_C*G.delta)*expmat(-I_C*0.5*G.alpha*SX)*expmat(-I_C*0.5*G.beta*SZ)*expmat(-I_C*0.5*G.gamma*SX);
}

// |eta_s> = (|0> + e^{i(s pi + eta)} |1>)/sqrt(2), Eq. (2)
cx_vec meas_ket(double eta, int s)
{
	cx_vec m(2);
	m(0) = 1.0/sqrt(2.0);
	m(1) = exp(I_C*(s*M_PI + eta))/sqrt(2.0);
	return m;
}

// columns j = 0,1:  U (|j> x |+>^{N-1}),  U = exp(-i t H_LR),  qubit 1 = most significant bit
cx_mat evolved_inputs(int N, double alpha_int, double time = M_PI)
{
	uword dim = 1u << N;
	cx_mat psi(dim, 2, fill::zeros);
	double amp = 1.0/sqrt(double(1u << (N - 1)));
	for (uword b = 0; b < dim; b++)
	{
		double E = 0.0;
		for (int k = 0; k < N; k++)
			for (int l = k + 1; l < N; l++)
				E += pow(double(l - k), -alpha_int)*((b >> (N - 1 - k)) & 1)*((b >> (N - 1 - l)) & 1);
		psi(b, (b >> (N - 1)) & 1) = amp*exp(-I_C*time*E);
	}
	return psi;
}

// K(:, j) = (<m_1| x ... x <m_n| x I) psi(:, j): the 2x2 map input -> output for one outcome string
cx_mat kraus(const cx_mat& psi, const vector<cx_vec>& kets)
{
	cx_mat K(2, 2);
	for (int j = 0; j < 2; j++)
	{
		cx_vec v = psi.col(j);
		for (size_t k = 0; k < kets.size(); k++)
		{
			uword rest = v.n_elem/2;
			cx_mat M(v.memptr(), rest, 2);          // M(r, b) = v[b*rest + r], b = state of the leading qubit
			cx_vec w = M*conj(kets[k]);
			v = w;
		}
		K.col(j) = v;
	}
	return K;
}

// branch value of one outcome for Pauli sx^x sz^z:  sum_i Tr( D s_i D^dag P K s_i K^dag P^dag )  (your formula)
double branch_value(const cx_mat target[3], const cx_mat& P, const cx_mat& K)
{
	cx_mat paulis[3] = {SX, SY, SZ};
	double val = 0.0;
	for (int i = 0; i < 3; i++)
		val += real(trace(target[i]*P*K*paulis[i]*K.t()*P.t()));
	return val;
}

// fidelity of a channel given by a list of (already corrected) Kraus operators, Eq. (12)
double fidelity_from_kraus(const cx_mat target[3], const vector<cx_mat>& A)
{
	cx_mat paulis[3] = {SX, SY, SZ};
	double sum = 0.0;
	for (int i = 0; i < 3; i++)
	{
		cx_mat L(2, 2, fill::zeros);
		for (const auto& a : A) L += a*paulis[i]*a.t();
		sum += real(trace(target[i]*L));
	}
	return 0.5 + sum/12.0;
}

cx_mat Pauli(int x, int z) { return powmat(SX, x)*powmat(SZ, z); }

// one 5-qubit block (Fig. 1(a)): Kraus operators, best affine rule 
// and best outcome-wise Paulis
struct Block { cx_mat K[16]; int c[5], d[5]; int ox[16], oz[16]; };

Block optimise_block(double alpha_int, const Gate& G)
{
	Block B;
	cx_mat D = rot_unit(G), target[3] = {D*SX*D.t(), D*SY*D.t(), D*SZ*D.t()};
	cx_mat psi = evolved_inputs(5, alpha_int);
	double g[16][2][2];
	for (int s = 0; s < 16; s++)
	{
		int s1 = (s >> 3) & 1, s2 = (s >> 2) & 1, s3 = (s >> 1) & 1, s4 = s & 1;
		vector<cx_vec> kets = {meas_ket(0.0, s1), meas_ket(-G.gamma*pow(-1, s1), s2),
		                       meas_ket(-G.beta*pow(-1, s2), s3), meas_ket(-G.alpha*pow(-1, s1 + s3), s4)};
		B.K[s] = kraus(psi, kets);
		for (int x = 0; x < 2; x++)
			for (int z = 0; z < 2; z++)
				g[s][x][z] = branch_value(target, Pauli(x, z), B.K[s]);
	}
	double best = -1e9;
	for (int c = 0; c < 32; c++)
		for (int d = 0; d < 32; d++)
		{
			int cb[5], db[5];
			for (int k = 0; k < 5; k++) { cb[k] = (c >> (4 - k)) & 1; db[k] = (d >> (4 - k)) & 1; }   // c1..c5, d1..d5
			double sum = 0.0;
			for (int s = 0; s < 16; s++)
			{
				int sk[4] = {(s >> 3) & 1, (s >> 2) & 1, (s >> 1) & 1, s & 1};
				int x = cb[4], z = db[4];
				for (int k = 0; k < 4; k++) { x += cb[k]*sk[k]; z += db[k]*sk[k]; }
				sum += g[s][x % 2][z % 2];
			}
			if (sum > best) { best = sum; for (int k = 0; k < 5; k++) { B.c[k] = cb[k]; B.d[k] = db[k]; } }
		}
	for (int s = 0; s < 16; s++)
	{
		double m = -1e9;
		for (int x = 0; x < 2; x++)
			for (int z = 0; z < 2; z++)
				if (g[s][x][z] > m) { m = g[s][x][z]; B.ox[s] = x; B.oz[s] = z; }
	}
	return B;
}

int affine_bit(const int coef[5], int s1, int s2, int s3, int s4)
{
	return (coef[0]*s1 + coef[1]*s2 + coef[2]*s3 + coef[3]*s4 + coef[4]) % 2;
}

int main()
{
	// ---- the two gates: D1 acts first (block 1, qubits 1-4), D2 second (block 2, qubits 5-8) ----
	string label = "H_P";
	Gate G1 = {M_PI/2.0, M_PI/2.0, M_PI/2.0, M_PI/2.0};   // D1 = H
	// Gate G2 = {0.0, M_PI/4.0, 0.0, 0.0};                  // D2 = T
	Gate G2 = {0.0, M_PI/2.0, 0.0, 0.0};                  // D2 = phase
	// identity: {0,0,0,0};  Rz(pi/2): {0, M_PI/2.0, 0, 0};  T: {0, M_PI/4.0, 0, 0};  H: {M_PI/2.0, M_PI/2.0, M_PI/2.0, M_PI/2.0}

	cx_mat D = rot_unit(G2)*rot_unit(G1);                  // D = D2 D1
	cx_mat target[3] = {D*SX*D.t(), D*SY*D.t(), D*SZ*D.t()};

	ofstream out("concat_" + label + ".dat");
	// out << "# alpha  F_C1_affine  F_C1_outcomewise  F_C2_composed(Eq.17)  F_C2_outcomewise\n";

	for (int ia = 0; ia <= 300; ia++)
	{
		double alpha_int = ia*0.02;

		// ---------------- C1: two separate blocks ----------------
		Block B1 = optimise_block(alpha_int, G1), B2 = optimise_block(alpha_int, G2);
		vector<cx_mat> A_aff, A_ow;
		for (int s = 0; s < 16; s++)
			for (int t = 0; t < 16; t++)
			{
				int s1 = (s >> 3) & 1, s2 = (s >> 2) & 1, s3 = (s >> 1) & 1, s4 = s & 1;
				int t1 = (t >> 3) & 1, t2 = (t >> 2) & 1, t3 = (t >> 1) & 1, t4 = t & 1;
				cx_mat P1 = Pauli(affine_bit(B1.c, s1, s2, s3, s4), affine_bit(B1.d, s1, s2, s3, s4));
				cx_mat P2 = Pauli(affine_bit(B2.c, t1, t2, t3, t4), affine_bit(B2.d, t1, t2, t3, t4));
				A_aff.push_back(P2*B2.K[t]*P1*B1.K[s]);
				A_ow.push_back(Pauli(B2.ox[t], B2.oz[t])*B2.K[t]*Pauli(B1.ox[s], B1.oz[s])*B1.K[s]);
			}
		double F_C1_aff = fidelity_from_kraus(target, A_aff);
		double F_C1_ow  = fidelity_from_kraus(target, A_ow);

		// ---------------- C2: one 9-qubit resource ----------------
		cx_mat psi9 = evolved_inputs(9, alpha_int);
		double sum_comp = 0.0, sum_ow = 0.0;
		for (int s = 0; s < 256; s++)
		{
			int sk[8];
			for (int k = 0; k < 8; k++) sk[k] = (s >> (7 - k)) & 1;            // sk[0] = s1, ..., sk[7] = s8
			int s1 = sk[0], s2 = sk[1], s3 = sk[2], s4 = sk[3], s5 = sk[4], s6 = sk[5], s7 = sk[6], s8 = sk[7];
			// adaptive angles of Eq. (15): q_k = s_{k-1} + s_{k-3} + ...
			vector<cx_vec> kets = {meas_ket(0.0, s1),
			                       meas_ket(-G1.gamma*pow(-1, s1), s2),
			                       meas_ket(-G1.beta*pow(-1, s2), s3),
			                       meas_ket(-G1.alpha*pow(-1, s1 + s3), s4),
			                       meas_ket(0.0, s5),
			                       meas_ket(-G2.gamma*pow(-1, s1 + s3 + s5), s6),
			                       meas_ket(-G2.beta*pow(-1, s2 + s4 + s6), s7),
			                       meas_ket(-G2.alpha*pow(-1, s1 + s3 + s5 + s7), s8)};
			cx_mat K = kraus(psi9, kets);
			double g[2][2];
			for (int x = 0; x < 2; x++)
				for (int z = 0; z < 2; z++)
					g[x][z] = branch_value(target, Pauli(x, z), K);
			// (c) composed rule, Eq. (17): exponents of the two 5-qubit block rules added mod 2
			int xc = (affine_bit(B1.c, s1, s2, s3, s4) + affine_bit(B2.c, s5, s6, s7, s8)) % 2;
			int zc = (affine_bit(B1.d, s1, s2, s3, s4) + affine_bit(B2.d, s5, s6, s7, s8)) % 2;
			sum_comp += g[xc][zc];
			// (d) outcome-wise: best Pauli for this outcome string
			sum_ow += max(max(g[0][0], g[0][1]), max(g[1][0], g[1][1]));
		}
		double F_C2_comp = 0.5 + sum_comp/12.0;
		double F_C2_ow   = 0.5 + sum_ow/12.0;

		out << alpha_int << "\t" << F_C1_aff << "\t" << F_C1_ow << "\t" << F_C2_comp << "\t" << F_C2_ow << "\n";
		if (ia % 25 == 0)
			cout << "alpha = " << alpha_int << "\t C1 = " << F_C1_aff << " / " << F_C1_ow
			     << "\t C2 = " << F_C2_comp << " / " << F_C2_ow << endl;
	}
	out.close();
	return 0;
}
