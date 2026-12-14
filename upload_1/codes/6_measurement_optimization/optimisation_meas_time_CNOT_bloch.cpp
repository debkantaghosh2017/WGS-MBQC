#include <iostream>
#include <fstream>
#include <armadillo>
#include <nlopt.hpp>
#include </Users/debkanta/QIClib-1.0.3/include/QIClib>

using namespace std;
using namespace arma;
using namespace qic;

struct channel_data
{
    cx_mat initial;
    vec energy;
    cx_mat target_correction[16];
    int choice[4096][4];
};

// Prepare the CNOT channel once per alpha, outside the optimizer.
void prepare_channel(double alpha_int, channel_data &data)
{
    complex<double> i(0.0,1.0);
    cx_mat sigmax={{0,1.0+i*0.0},{1,0}};
    cx_mat I=eye<cx_mat>(2,2);
    vec zero={1,0};
    vec one={0,1};
    cx_vec zerox=(1.0+i*0.0)*(zero+one)/sqrt(2.0);

    // The Hamiltonian is diagonal, so its diagonal entries are its energies.
    // Each pair contributes only when both qubits are 1; no eigensolver is needed.
    data.energy.zeros(16);
    double diagonal_strength=1.0/pow(sqrt(2.0),alpha_int);
    double distant_strength=1.0/pow(2.0,alpha_int);

    for (int n=0; n<16; ++n)
    {
        int q1=n/8;
        int q2=(n/4)%2;
        int q3=(n/2)%2;
        int q4=n%2;
        data.energy(n)=q1*q2+q2*q3+q2*q4
                  +distant_strength*q1*q3
                  +diagonal_strength*(q1*q4+q3*q4);
    }

    cx_mat S24=(tensor(tensor(zero,trans(zero)),I,I)+tensor(tensor(one,trans(one)),I,sigmax))
              *(tensor(I,I,tensor(zero,trans(zero)))+tensor(sigmax,I,tensor(one,trans(one))))
              *(tensor(tensor(zero,trans(zero)),I,I)+tensor(tensor(one,trans(one)),I,sigmax));
    cx_mat input=tensor(eye<cx_mat>(4,4),zerox,zerox);
    data.initial=tensor(I,S24)*input;

    cx_mat sigmaz={{1.0+i*0.0,0},{0,-1}};
    // Keep the target CNOT from the original code.
    cx_mat rot_unit=tensor(I,tensor(zero,trans(zero)))
                   +tensor(sigmax,tensor(one,trans(one)));
    // Preserve the original correction order: (Z^c X^d) tensor (Z^e X^f).
    cx_mat Z[2]={I,sigmaz};
    cx_mat X[2]={I,sigmax};
    for (int c=0; c<2; ++c)
    for (int d=0; d<2; ++d)
    for (int e=0; e<2; ++e)
    for (int f=0; f<2; ++f)
    {
        int p=8*c+4*d+2*e+f;
        cx_mat correction=tensor(Z[c]*X[d],Z[e]*X[f]);
        data.target_correction[p]=rot_unit.t()*correction;
    }

    // The correction exponents are c1*s1+c2*s2+c3, and similarly for d,e,f.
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

void prepare_scores(const vector<double> &x, const channel_data &data,
                    double score[4][16])
{
    complex<double> i(0.0,1.0);
    cx_mat I=eye<cx_mat>(2,2);
    // x[0..3] are the two measurement directions (eta, Theta); x[4] is time.
    double time=x[4];
    cx_mat evolved=data.initial;
    for (int n=0; n<16; ++n)
        evolved.row(n)*=exp(-i*time*data.energy(n));
    // Bloch sphere, Eq. (22): |Theta,eta;s> = cos((Theta-s*pi)/2)|0> + e^{i eta} sin((Theta-s*pi)/2)|1>.
    // x[2q] = eta, x[2q+1] = Theta of qubit q. Theta = pi/2 gives the previous xy-plane basis.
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
        cx_mat branch=measurement_row*evolved;
        for (int p=0; p<16; ++p)
        {
            // Exact average CNOT fidelity: (4 + sum_s |trace(U.t()*C_s*K_s)|^2)/20.
            complex<double> overlap=trace(data.target_correction[p]*branch);
            score[s][p]=std::norm(overlap)/20.0;
        }
    }
}

double myfunc(const vector<double> &x, vector<double> &grad, void *my_func_data)
{
    const channel_data &data=*(const channel_data *)my_func_data;
    double score[4][16];
    prepare_scores(x,data,score);
    double max_fid=0.0;
    // All 4096 affine Pauli correction choices, in the original Z*X order.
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

int main()
{
    // Columns: alpha_int, maximum fidelity, optimized time.
    ofstream out("opt_meas_time_CNOT_bloch.dat");
    // if (!out)
    // {
    //     cerr<<"Could not open the output file."<<endl;
    //     return 1;
    // }
    channel_data data;
    // Preserve the alpha range in the current CNOT code.
    for (int ia=0; ia<=1200; ++ia)
    {
        double alpha_int=ia*0.01;
        prepare_channel(alpha_int,data);
        int N_num=5;
        nlopt::opt opt(nlopt::GN_ISRES,N_num);
        vector<double> lb(N_num,0.0);
        vector<double> ub(N_num,2.0*M_PI);
        ub[1]=M_PI; ub[3]=M_PI;      // Theta in [0, pi]; eta and time in [0, 2*pi].
        opt.set_lower_bounds(lb);
        opt.set_upper_bounds(ub);
        opt.set_max_objective(myfunc,&data);
        vector<double> x(N_num,0.1);
        x[1]=M_PI/2.0; x[3]=M_PI/2.0; // Start in the xy-plane,
        x[4]=M_PI;                    // at the previous fixed time.
        opt.set_maxeval(200000);
        opt.set_xtol_rel(0.0001);
        double max;
        opt.optimize(x,max);
        out<<alpha_int<<"\t"<<max<<"\t"<<x[4]<<endl;
    }
    return 0;
}
