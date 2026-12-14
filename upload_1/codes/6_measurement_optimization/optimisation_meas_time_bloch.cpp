#include <iostream>
#include <fstream>
#include <armadillo>
#include <nlopt.hpp>
#include </Users/debkanta/QIClib-1.0.3/include/QIClib>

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

// Stored quantities shared by all evaluations of the measurement angles.
struct channel_data
{
    cx_mat initial;
    vec energies;
    cx_mat target_correction[4];
    int parity[32][16];
};

void prepare_channel(double alpha_int, channel_data &data)
{
    complex<double> i(0.0,1.0);
    cx_mat I=eye<cx_mat>(2,2);
    cx_mat sigmax={{0,1.0+i*0.0},{1,0}};
    cx_mat sigmaz={{1.0+i*0.0,0},{0,-1}};
    cx_vec zerox(2,fill::ones);
    zerox/=sqrt(2.0);
    cx_vec environment=tensor_pow(zerox,4);

    // This 32 by 2 matrix evolves any input qubit with four |+> qubits.
    // The Hamiltonian is diagonal: a pair contributes only if both bits are 1.
    data.initial=tensor(I,environment);
    data.energies.zeros(32);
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
        data.energies(n)=energy;
    }

      cx_mat rotation=rot_unit(M_PI/2.0,M_PI/2.0,M_PI/2.0,M_PI/2.0); //   Hadamard gate
    // cx_mat rotation=rot_unit(0.0,M_PI/2.0,0.0,0.0); //  pahse gate
    // cx_mat rotation=rot_unit(0.0,M_PI/4.0,0.0,0.0); //  T gate
    // cx_mat rotation=rot_unit(0.0,0.0,0.0,0.0); //  Identity gate 

    cx_mat X[2]={I,sigmax};
    cx_mat Z[2]={I,sigmaz};
    for (int c=0; c<2; ++c)
    for (int d=0; d<2; ++d)
        data.target_correction[2*c+d]=rotation.t()*X[c]*Z[d];

    // c=16*c1+8*c2+4*c3+2*c4+c5: all 32 binary coefficient choices.
    for (int c=0; c<32; ++c)
    for (int s=0; s<16; ++s)
    {
        int c1=(c/16)%2, c2=(c/8)%2, c3=(c/4)%2, c4=(c/2)%2, c5=c%2;
        int s1=s/8, s2=(s/4)%2, s3=(s/2)%2, s4=s%2;
        data.parity[c][s]=(c1*s1+c2*s2+c3*s3+c4*s4+c5)%2;
    }
}

void prepare_measurements(const vector<double> &x, cx_mat measurement_row[16])
{
    complex<double> i(0.0,1.0);
    cx_mat I=eye<cx_mat>(2,2);
    cx_rowvec measurement[4][2];
    for (int q=0; q<4; ++q)
    {
        // Bloch sphere, Eq. (22): |Theta,eta;s> = cos((Theta-s*pi)/2)|0> + e^{i eta} sin((Theta-s*pi)/2)|1>.
        // x[2q] = eta, x[2q+1] = Theta of qubit q. Theta = pi/2 gives the previous xy-plane basis.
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
        measurement_row[s]=tensor(measurement[0][s1],measurement[1][s2],
                                      measurement[2][s3],measurement[3][s4],I);
    }
}

void prepare_scores(double time, const cx_mat measurement_row[16],
                    const channel_data &data, double score[16][4])
{
    complex<double> i(0.0,1.0);
    cx_mat evolved=data.initial;
    for (int n=0; n<32; ++n)
        evolved.row(n)*=exp(-i*time*data.energies(n));

    for (int s=0; s<16; ++s)
    {
        cx_mat branch=measurement_row[s]*evolved;
        for (int p=0; p<4; ++p)
        {
            // Same average fidelity as the original three-Pauli expression:
            // F = (2 + sum_s |trace(U_target.t()*correction_s*branch_s)|^2)/6.
            complex<double> overlap=trace(data.target_correction[p]*branch);
            score[s][p]=std::norm(overlap)/6.0;
        }
    }
}

double myfunc(const vector<double> &x, vector<double> &grad, void *my_func_data)
{
    const channel_data &data=*(const channel_data *)my_func_data;
    double score[16][4];
    cx_mat measurement_row[16];
    prepare_measurements(x,measurement_row);
    double max_fid=0.0;

    // x[0..7] are the four measurement directions (eta, Theta); x[8] is time.
    double time=x[8];
    prepare_scores(time,measurement_row,data,score);
    // Search the same 1024 correction choices for this set of angles and time.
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

int main()
{
    // Output columns: alpha_int, maximum fidelity, optimized time.

    ofstream out("opt_meas_time_bloch_H.dat"); // Hadamard gate
    // ofstream out("opt_meas_time_bloch_P.dat");      //   phase gate
    // ofstream out("opt_meas_time_bloch_T.dat");     //   T gate
    // ofstream out("opt_meas_time_bloch_I.dat");     //   Identity gate
    // if (!out)
    // {
    //     cerr<<"Could not open the output file."<<endl;
    //     return 1;
    // }
    channel_data data;
    for (int ia=0; ia<=600; ++ia)
    {
        cout<<ia<<endl;
        double alpha_int=ia*0.01;
        prepare_channel(alpha_int,data);
        int N_num=9;
        nlopt::opt opt(nlopt::GN_ISRES,N_num);
        vector<double> lb(N_num,0.0);
        vector<double> ub(N_num,2.0*M_PI);
        for (int q=0; q<4; ++q) ub[2*q+1]=M_PI;   // Theta in [0, pi]; eta and time in [0, 2*pi].
        opt.set_lower_bounds(lb);
        opt.set_upper_bounds(ub);
        opt.set_max_objective(myfunc,&data);
        vector<double> x(N_num,0.1);
        for (int q=0; q<4; ++q) x[2*q+1]=M_PI/2.0; // Start in the xy-plane,
        x[8]=M_PI;                                 // at the previous fixed time.
        opt.set_maxeval(200000);
        opt.set_xtol_rel(0.0001);
        double max;
        opt.optimize(x,max);
        out<<alpha_int<<"\t"<<max<<"\t"<<x[8]<<endl;
    }
    return 0;
}
