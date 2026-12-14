// Non-adaptive measurement optimization on the whole Bloch sphere, t = pi/J, CNOT gate.
// For every alpha the 4 angles (eta_1, Theta_1, eta_2, Theta_2) are optimized twice:
//   (a) with the affine correction rule (best of the 4096 rules),
//   (b) with outcome-wise Pauli corrections (best of the 16 two-qubit Paulis for each of the 4 outcomes).
// Output columns: alpha, F_affine, F_outcomewise.
#include <iostream>
#include <fstream>
#include <algorithm>
#include <armadillo>
#include <nlopt.hpp>
#include <QIClib>

using namespace std;
using namespace arma;
using namespace qic;

struct channel_data
{
    cx_mat evolved;
    cx_mat target_correction[16];
    int choice[4096][4];
};

void prepare_channel(double alpha_int, channel_data &data)
{
    complex<double> i(0.0,1.0);
    cx_mat sigmax={{0,1.0+i*0.0},{1,0}};
    cx_mat I=eye<cx_mat>(2,2);
    vec zero={1,0};
    vec one={0,1};
    cx_vec zerox=(1.0+i*0.0)*(zero+one)/sqrt(2.0);

    // The Hamiltonian is diagonal: each pair contributes only when both qubits are 1.
    vec energy(16,fill::zeros);
    double diagonal_strength=1.0/pow(sqrt(2.0),alpha_int);
    double distant_strength=1.0/pow(2.0,alpha_int);
    for (int n=0; n<16; ++n)
    {
        int q1=n/8, q2=(n/4)%2, q3=(n/2)%2, q4=n%2;
        energy(n)=q1*q2+q2*q3+q2*q4+distant_strength*q1*q3+diagonal_strength*(q1*q4+q3*q4);
    }

    cx_mat S24=(tensor(tensor(zero,trans(zero)),I,I)+tensor(tensor(one,trans(one)),I,sigmax))
              *(tensor(I,I,tensor(zero,trans(zero)))+tensor(sigmax,I,tensor(one,trans(one))))
              *(tensor(tensor(zero,trans(zero)),I,I)+tensor(tensor(one,trans(one)),I,sigmax));
    cx_mat input=tensor(eye<cx_mat>(4,4),zerox,zerox);
    data.evolved=tensor(I,S24)*input;
    for (int n=0; n<16; ++n)
        data.evolved.row(n)*=exp(-i*M_PI*energy(n));            // t = pi/J

    cx_mat sigmaz={{1.0+i*0.0,0},{0,-1}};
    cx_mat rot_unit=tensor(I,tensor(zero,trans(zero)))
                   +tensor(sigmax,tensor(one,trans(one)));
    // Correction order: (Z^c X^d) tensor (Z^e X^f).
    cx_mat Z[2]={I,sigmaz};
    cx_mat X[2]={I,sigmax};
    for (int c=0; c<2; ++c)
    for (int d=0; d<2; ++d)
    for (int e=0; e<2; ++e)
    for (int f=0; f<2; ++f)
        data.target_correction[8*c+4*d+2*e+f]=rot_unit.t()*tensor(Z[c]*X[d],Z[e]*X[f]);

    // Affine rule: each exponent is c1*s1+c2*s2+c3.
    int parity[8][4];
    for (int c=0; c<8; ++c)
    for (int s1=0; s1<2; ++s1)
    for (int s2=0; s2<2; ++s2)
        parity[c][2*s1+s2]=((c/4)*s1+((c/2)%2)*s2+c%2)%2;
    int n=0;
    for (int c=0; c<8; ++c)
    for (int d=0; d<8; ++d)
    for (int e=0; e<8; ++e)
    for (int f=0; f<8; ++f)
    {
        for (int s=0; s<4; ++s)
            data.choice[n][s]=8*parity[c][s]+4*parity[d][s]+2*parity[e][s]+parity[f][s];
        ++n;
    }
}

void prepare_scores(const vector<double> &x, const channel_data &data, double score[4][16])
{
    complex<double> i(0.0,1.0);
    cx_mat I=eye<cx_mat>(2,2);
    // Bloch sphere, Eq. (22): |Theta,eta;s> = cos((Theta-s*pi)/2)|0> + e^{i eta} sin((Theta-s*pi)/2)|1>.
    // x[2q] = eta, x[2q+1] = Theta of qubit q (non-adaptive).
    cx_rowvec measurement[2][2];
    for (int q=0; q<2; ++q)
    {
        double eta=x[2*q], Theta=x[2*q+1];
        for (int s=0; s<2; ++s)
            measurement[q][s]=cx_rowvec({cos((Theta-s*M_PI)/2.0), sin((Theta-s*M_PI)/2.0)*exp(-i*eta)});
    }
    for (int s1=0; s1<2; ++s1)
    for (int s2=0; s2<2; ++s2)
    {
        int s=2*s1+s2;
        cx_mat measurement_row=tensor(measurement[0][s1],measurement[1][s2],I,I);
        cx_mat branch=measurement_row*data.evolved;
        for (int p=0; p<16; ++p)
        {
            // F = (4 + sum_s |trace(U.t()*C_s*K_s)|^2)/20.
            complex<double> overlap=trace(data.target_correction[p]*branch);
            score[s][p]=std::norm(overlap)/20.0;
        }
    }
}

// (a) affine rule: the best of the 4096 correction choices
double fid_affine(const vector<double> &x, vector<double> &grad, void *my_func_data)
{
    const channel_data &data=*(const channel_data *)my_func_data;
    double score[4][16];
    prepare_scores(x,data,score);
    double max_fid=0.0;
    for (int n=0; n<4096; ++n)
    {
        double fid=0.2;
        for (int s=0; s<4; ++s)
            fid+=score[s][data.choice[n][s]];
        if (fid>max_fid)
            max_fid=fid;
    }
    return max_fid;
}

// (b) outcome-wise: the best of the 16 Paulis for each outcome
double fid_outcomewise(const vector<double> &x, vector<double> &grad, void *my_func_data)
{
    const channel_data &data=*(const channel_data *)my_func_data;
    double score[4][16];
    prepare_scores(x,data,score);
    double fid=0.2;
    for (int s=0; s<4; ++s)
        fid+=*max_element(score[s],score[s]+16);
    return fid;
}

// Global search (GN_ISRES), then a local refinement (Nelder-Mead) from the global result and from
// each point in 'starts'. Returns the best fidelity; x returns the best angles.
double optimise(nlopt::vfunc f, channel_data &data, vector< vector<double> > starts, vector<double> &x)
{
    int N_num=4;
    vector<double> lb(N_num,0.0);
    vector<double> ub={2.0*M_PI,M_PI,2.0*M_PI,M_PI};            // Theta in [0, pi], eta in [0, 2*pi]

    nlopt::opt opt(nlopt::GN_ISRES,N_num);
    opt.set_lower_bounds(lb);
    opt.set_upper_bounds(ub);
    opt.set_max_objective(f,&data);
    opt.set_maxeval(20000);
    opt.set_xtol_rel(0.0001);
    x=starts[0];
    double best;
    opt.optimize(x,best);
    starts.push_back(x);

    for (size_t k=0; k<starts.size(); ++k)
    {
        nlopt::opt local(nlopt::LN_NELDERMEAD,N_num);
        local.set_lower_bounds(lb);
        local.set_upper_bounds(ub);
        local.set_max_objective(f,&data);
        local.set_maxeval(5000);
        local.set_xtol_rel(1e-8);
        vector<double> y=starts[k];
        double value;
        local.optimize(y,value);
        if (value>best) { best=value; x=y; }
    }
    return best;
}

int main()
{
    ofstream out("opt_meas_nonadaptive_bloch_CNOT.dat");
    channel_data data;
    vector<double> x_aff={0.0,M_PI/2.0,0.0,M_PI/2.0}, x_ow=x_aff;   // start at the pMBQC X-basis measurements
    for (int ia=0; ia<=1200; ++ia)
    {
        double alpha_int=ia*0.01;
        prepare_channel(alpha_int,data);
        // starting points: the optimum of the previous alpha; for outcome-wise also the affine optimum
        double F_aff=optimise(fid_affine,data,{x_aff},x_aff);
        double F_ow =optimise(fid_outcomewise,data,{x_ow,x_aff},x_ow);
        out<<alpha_int<<"\t"<<F_aff<<"\t"<<F_ow<<endl;
        if (ia%100==0) cout<<alpha_int<<"\t"<<F_aff<<"\t"<<F_ow<<endl;
    }
    return 0;
}
