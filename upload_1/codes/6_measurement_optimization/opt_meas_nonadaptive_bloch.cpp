// Non-adaptive measurement optimization on the whole Bloch sphere, t = pi/J, single-qubit gates.
// For every alpha the 8 angles (eta_k, Theta_k), k = 1..4, are optimized twice:
//   (a) with the affine correction rule of Eq. (8) (best of the 1024 rules),
//   (b) with outcome-wise Pauli corrections (best Pauli for each of the 16 outcome strings).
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

cx_mat rot_unit(double alpha, double beta, double gamma, double delta)
{
    complex<double> i(0.0,1.0);
    mat sigmax={{0,1},{1,0}};
    mat sigmaz={{1,0},{0,-1}};
    cx_mat rotation=exp(-i*delta)*expmat(-i*0.5*alpha*sigmax)
                   *expmat(-i*0.5*beta*sigmaz)*expmat(-i*0.5*gamma*sigmax);
    return rotation;
}

struct channel_data
{
    cx_mat evolved;
    cx_mat target_correction[4];
    int parity[32][16];
};

void prepare_channel(double alpha_int, channel_data &data)
{
    complex<double> i(0.0,1.0);
    double time=M_PI;
    cx_mat I=eye<cx_mat>(2,2);
    cx_mat sigmax={{0,1.0+i*0.0},{1,0}};
    cx_mat sigmaz={{1.0+i*0.0,0},{0,-1}};
    cx_vec zerox(2,fill::ones);
    zerox/=sqrt(2.0);
    cx_vec environment=tensor_pow(zerox,4);

    // 32 by 2 matrix: any input qubit evolved together with four |+> qubits.
    data.evolved=tensor(I,environment);
    double strength[5]={0,0,0,0,0};
    for (int distance=1; distance<5; ++distance)
        strength[distance]=pow(distance,-alpha_int);
    for (int n=0; n<32; ++n)
    {
        int bit[5];
        for (int q=0; q<5; ++q)
            bit[q]=(n>>(4-q))&1;
        double energy=0.0;
        for (int u=0; u<4; ++u)
        for (int v=u+1; v<5; ++v)
            energy+=strength[v-u]*bit[u]*bit[v];
        data.evolved.row(n)*=exp(-i*time*energy);
    }

    cx_mat rotation=rot_unit(M_PI/2.0,M_PI/2.0,M_PI/2.0,M_PI/2.0); //   Hadamard gate
    // cx_mat rotation=rot_unit(0.0,M_PI/2.0,0.0,0.0); //  phase gate
    // cx_mat rotation=rot_unit(0.0,M_PI/4.0,0.0,0.0); //  T gate
    // cx_mat rotation=rot_unit(0.0,0.0,0.0,0.0); //  Identity gate

    cx_mat X[2]={I,sigmax};
    cx_mat Z[2]={I,sigmaz};
    for (int c=0; c<2; ++c)
    for (int d=0; d<2; ++d)
        data.target_correction[2*c+d]=rotation.t()*X[c]*Z[d];

    // c=16*c1+8*c2+4*c3+2*c4+c5: all 32 binary coefficient choices (affine rule).
    for (int c=0; c<32; ++c)
    for (int s=0; s<16; ++s)
    {
        int c1=(c/16)%2, c2=(c/8)%2, c3=(c/4)%2, c4=(c/2)%2, c5=c%2;
        int s1=s/8, s2=(s/4)%2, s3=(s/2)%2, s4=s%2;
        data.parity[c][s]=(c1*s1+c2*s2+c3*s3+c4*s4+c5)%2;
    }
}

void prepare_scores(const vector<double> &x, const channel_data &data, double score[16][4])
{
    complex<double> i(0.0,1.0);
    cx_mat I=eye<cx_mat>(2,2);
    // Bloch sphere, Eq. (22): |Theta,eta;s> = cos((Theta-s*pi)/2)|0> + e^{i eta} sin((Theta-s*pi)/2)|1>.
    // x[2q] = eta, x[2q+1] = Theta of qubit q (non-adaptive: the same for all earlier outcomes).
    cx_rowvec measurement[4][2];
    for (int q=0; q<4; ++q)
    {
        double eta=x[2*q], Theta=x[2*q+1];
        for (int s=0; s<2; ++s)
            measurement[q][s]=cx_rowvec({cos((Theta-s*M_PI)/2.0), sin((Theta-s*M_PI)/2.0)*exp(-i*eta)});
    }
    for (int s1=0; s1<2; ++s1)
    for (int s2=0; s2<2; ++s2)
    for (int s3=0; s3<2; ++s3)
    for (int s4=0; s4<2; ++s4)
    {
        int s=8*s1+4*s2+2*s3+s4;
        cx_mat measurement_row=tensor(measurement[0][s1],measurement[1][s2],
                                      measurement[2][s3],measurement[3][s4],I);
        cx_mat branch=measurement_row*data.evolved;
        for (int p=0; p<4; ++p)
        {
            // F = (2 + sum_s |trace(U_target.t()*correction_s*branch_s)|^2)/6.
            complex<double> overlap=trace(data.target_correction[p]*branch);
            score[s][p]=std::norm(overlap)/6.0;
        }
    }
}

// (a) affine rule: the best of the 1024 correction choices
double fid_affine(const vector<double> &x, vector<double> &grad, void *my_func_data)
{
    const channel_data &data=*(const channel_data *)my_func_data;
    double score[16][4];
    prepare_scores(x,data,score);
    double max_fid=0.0;
    for (int c=0; c<32; ++c)
    for (int d=0; d<32; ++d)
    {
        double fid=1.0/3.0;
        for (int s=0; s<16; ++s)
            fid+=score[s][2*data.parity[c][s]+data.parity[d][s]];
        if (fid>max_fid)
            max_fid=fid;
    }
    return max_fid;
}

// (b) outcome-wise: the best of the 4 Paulis for each outcome string
double fid_outcomewise(const vector<double> &x, vector<double> &grad, void *my_func_data)
{
    const channel_data &data=*(const channel_data *)my_func_data;
    double score[16][4];
    prepare_scores(x,data,score);
    double fid=1.0/3.0;
    for (int s=0; s<16; ++s)
        fid+=*max_element(score[s],score[s]+4);
    return fid;
}

// Global search (GN_ISRES), then a local refinement (Nelder-Mead) from the global result and from
// each point in 'starts'. Returns the best fidelity; x returns the best angles.
double optimise(nlopt::vfunc f, channel_data &data, vector< vector<double> > starts, vector<double> &x)
{
    int N_num=8;
    vector<double> lb(N_num,0.0);
    vector<double> ub(N_num,2.0*M_PI);
    for (int q=0; q<4; ++q) ub[2*q+1]=M_PI;      // Theta in [0, pi], eta in [0, 2*pi]

    nlopt::opt opt(nlopt::GN_ISRES,N_num);
    opt.set_lower_bounds(lb);
    opt.set_upper_bounds(ub);
    opt.set_max_objective(f,&data);
    opt.set_maxeval(200000);
    opt.set_xtol_rel(0.0001);
    x=starts[0];
    double best;
    opt.optimize(x,best);
    starts.push_back(x);

    // for (size_t k=0; k<starts.size(); ++k)
    // {
    //     nlopt::opt local(nlopt::LN_NELDERMEAD,N_num);
    //     local.set_lower_bounds(lb);
    //     local.set_upper_bounds(ub);
    //     local.set_max_objective(f,&data);
    //     local.set_maxeval(20000);
    //     local.set_xtol_rel(1e-8);
    //     vector<double> y=starts[k];
    //     double value;
    //     local.optimize(y,value);
    //     if (value>best) { best=value; x=y; }
    // }
    return best;
}

int main()
{
    ofstream out("opt_meas_nonadaptive_bloch_H.dat");     // Hadamard gate
    // ofstream out("opt_meas_nonadaptive_bloch_P.dat");   // phase gate
    // ofstream out("opt_meas_nonadaptive_bloch_T.dat");   // T gate
    // ofstream out("opt_meas_nonadaptive_bloch_I.dat");   // Identity gate

    channel_data data;
    vector<double> x_aff(8,0.1), x_ow(8,0.1);
    for (int q=0; q<4; ++q) { x_aff[2*q+1]=M_PI/2.0; x_ow[2*q+1]=M_PI/2.0; }   // start in the xy-plane
    for (int ia=0; ia<=600; ++ia)
    {
        double alpha_int=ia*0.01;
        prepare_channel(alpha_int,data);
        // starting points: the optimum of the previous alpha; for outcome-wise also the affine optimum
        double F_aff=optimise(fid_affine,data,{x_aff},x_aff);
        double F_ow =optimise(fid_outcomewise,data,{x_ow,x_aff},x_ow);
        out<<alpha_int<<"\t"<<F_aff<<"\t"<<F_ow<<endl;
        // if (ia%50==0) cout<<alpha_int<<"\t"<<F_aff<<"\t"<<F_ow<<endl;
    }
    return 0;
}
