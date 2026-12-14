#include <iostream>
#include <fstream>
#include <iomanip>
#include <armadillo>
#include <QIClib>

using namespace std;
using namespace arma;
using namespace qic;

// Prepare everything that does not depend on time or the correction choice.
// Called once per alpha_int, before the time loop, as in the single-qubit code.
void prepare_channel(double alpha_int, vec &energy, cx_mat &initial,
                     cx_mat measurement[4])
{
    complex<double> i(0.0,1.0);
    cx_mat sigmax={{0,1.0+i*0.0},{1,0}};
    cx_mat I=eye<cx_mat>(2,2);
    vec zero={1,0};
    vec one={0,1};
    cx_vec zerox=(1.0+i*0.0)*(zero+one)/sqrt(2.0);
    cx_vec onex=(1.0+i*0.0)*(zero-one)/sqrt(2.0);

    // The Hamiltonian is diagonal, so its diagonal entries are its energies.
    // Each pair contributes only when both qubits are 1; no eigensolver is needed.
    energy.zeros(16);
    double diagonal_strength=1.0/pow(sqrt(2.0),alpha_int);
    double distant_strength=1.0/pow(2.0,alpha_int);

    for (int n=0; n<16; ++n)
    {
        int q1=n/8;
        int q2=(n/4)%2;
        int q3=(n/2)%2;
        int q4=n%2;
        energy(n)=q1*q2+q2*q3+q2*q4
                  +distant_strength*q1*q3
                  +diagonal_strength*(q1*q4+q3*q4);
    }

    cx_mat S24=(tensor(tensor(zero,trans(zero)),I,I)+tensor(tensor(one,trans(one)),I,sigmax))
              *(tensor(I,I,tensor(zero,trans(zero)))+tensor(sigmax,I,tensor(one,trans(one))))
              *(tensor(tensor(zero,trans(zero)),I,I)+tensor(tensor(one,trans(one)),I,sigmax));
    cx_mat input=tensor(eye<cx_mat>(4,4),zerox,zerox);
    initial=tensor(I,S24)*input;

    // lambda=1: measuring in the X basis lets us use bra vectors directly.
    cx_vec basis[2]={zerox,onex};
    for (int s1=0; s1<2; ++s1)
    for (int s2=0; s2<2; ++s2)
        measurement[2*s1+s2]=tensor(basis[s1].t(),basis[s2].t(),I,I);
}

// Compute the four measurement branches once per (alpha_int,time).
// Each branch is a 4 by 4 matrix mapping the input to the two output qubits.
void prepare_scores(double time, const vec &energy, const cx_mat &initial,
                    const cx_mat measurement[4], const cx_mat target_correction[16],
                    double score[4][16])
{
    complex<double> i(0.0,1.0);
    cx_mat evolved=initial;
    for (int n=0; n<16; ++n)
        evolved.row(n)*=exp(-i*time*energy(n));

    for (int s=0; s<4; ++s)
    {
        cx_mat branch=measurement[s]*evolved;
        for (int p=0; p<16; ++p)
        {
            // Exact average gate fidelity in dimension 4:
            // F = (4 + sum_s |trace(U_target.t()*correction_s*branch_s)|^2)/20.
            complex<double> overlap=trace(target_correction[p]*branch);
            score[s][p]=std::norm(overlap)/20.0;
        }
    }
}

int main()
{
    complex<double> i(0.0,1.0);
    cx_mat sigmax={{0,1.0+i*0.0},{1,0}};
    cx_mat sigmaz={{1.0+i*0.0,0},{0,-1}};
    cx_mat I=eye<cx_mat>(2,2);
    vec zero={1,0};
    vec one={0,1};

    // Keep the target CNOT from the original code.
    cx_mat rot_unit=tensor(I,tensor(zero,trans(zero)))
                   +tensor(sigmax,tensor(one,trans(one)));
    // Preserve the original correction order: (Z^c X^d) tensor (Z^e X^f).
    cx_mat Z[2]={I,sigmaz};
    cx_mat X[2]={I,sigmax};
    cx_mat target_correction[16];
    for (int c=0; c<2; ++c)
    for (int d=0; d<2; ++d)
    for (int e=0; e<2; ++e)
    for (int f=0; f<2; ++f)
    {
        int p=8*c+4*d+2*e+f;
        cx_mat correction=tensor(Z[c]*X[d],Z[e]*X[f]);
        target_correction[p]=rot_unit.t()*correction;
    }

    // Each group has three binary coefficients, hence eight choices.
    // For example, c=4*c1+2*c2+c3 and the exponent is c1*s1+c2*s2+c3.
    int parity[8][4];
    for (int c=0; c<8; ++c)
    for (int s1=0; s1<2; ++s1)
    for (int s2=0; s2<2; ++s2)
        parity[c][2*s1+s2]=((c/4)*s1+((c/2)%2)*s2+c%2)%2;

    int choice[4096][4];
    int coefficients[4096][12];
    int n=0;
    for (int c=0; c<8; ++c)
    for (int d=0; d<8; ++d)
    for (int e=0; e<8; ++e)
    for (int f=0; f<8; ++f)
    {
        for (int s=0; s<4; ++s)
            choice[n][s]=8*parity[c][s]+4*parity[d][s]+2*parity[e][s]+parity[f][s];
        int groups[4]={c,d,e,f};
        for (int g=0; g<4; ++g)
        {
            coefficients[n][3*g]=groups[g]/4;
            coefficients[n][3*g+1]=(groups[g]/2)%2;
            coefficients[n][3*g+2]=groups[g]%2;
        }
        ++n;
    }

    ofstream out("CNOT_alpha_time.dat");
    // ofstream out("cu_CNOT_time_alpha.dat");

    // if (!out_t || !out)
    // {
    //     cerr<<"Could not open the output files."<<endl;
    //     return 1;
    // }
    // out_t<<setprecision(15);
    // out<<setprecision(15);
    double score[4][16];
    vec energy;
    cx_mat initial, measurement[4];

    for (int ia=0; ia<=1200; ++ia)
    {
        double alpha_int=ia*0.01;
        prepare_channel(alpha_int,energy,initial,measurement);
        // cout<<"alpha_int = "<<alpha_int<<endl;

        for (int it=0; it<=630; ++it)
        {

            // double time=M_PI;
            double time=it*0.01;
            prepare_scores(time,energy,initial,measurement,target_correction,score);
            double max_fid=-1.0;
            int best=0;
            for (int n=0; n<4096; ++n)
            {
                double fid=0.2+score[0][choice[n][0]]+score[1][choice[n][1]]
                              +score[2][choice[n][2]]+score[3][choice[n][3]];
                if (fid>max_fid)
                {
                    max_fid=fid;
                    best=n;
                }
            }
            out<<alpha_int<<"\t"<<time<<"\t"<<max_fid<<'\n';
            // out<<alpha_int<<"\t"<<time;
            // for (int j=0; j<12; ++j)
            //     out<<"\t"<<coefficients[best][j];
            // out<<'\n';
        }
    }


    // if (!out_t || !out)
    // {
    //     cerr<<"Error writing the output files."<<endl;
    //     return 1;
    // }
    return 0;
}
