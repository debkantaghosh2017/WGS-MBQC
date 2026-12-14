#include <iostream>
#include <armadillo>
#include <fstream>
#include <QIClib>

using namespace std;
using namespace arma;
using namespace qic;

cx_cube proj(double lambda,double eta)
{	
	complex<double> i(0.0, 1.0);
	vec zero={1,0}; 
	vec one={0,1}; 
	cx_vec zero_eta=(1.0/sqrt(2.0))*(1.0+i*0.0)*(zero+exp(i*eta)*one);  
	cx_vec one_eta=(1.0+i*0.0)*(1/sqrt(2.0))*(zero-exp(i*eta)*one); 
	cx_mat I =(1.0+i*0.0)*eye(2,2);
	cx_cube proj_meas(2,2,2);
	proj_meas.slice(0)=sqrtmat(lambda*tensor(zero_eta,trans(zero_eta))+0.5*(1.0-lambda)*I);
	proj_meas.slice(1)=sqrtmat(lambda*tensor(one_eta,trans(one_eta))+0.5*(1.0-lambda)*I);

	return proj_meas;

}

cx_mat rot_unit(double alpha, double beta, double gamma, double delta)
{
	complex<double> i(0.0, 1.0);
	mat sigmax={{0,1},{1,0}};     //sigma x
	mat sigmaz={{1,0},{0,-1}};  
	cx_mat rotunit=exp(-i*delta)*expmat(-i*0.5*alpha*sigmax)*expmat(-i*0.5*beta*sigmaz)*expmat(-i*0.5*gamma*sigmax);

	return rotunit;

}

// These quantities do not depend on time or on the correction choice.
void prepare_channel(double alpha_int, double alpha, double beta, double gamma,
                     vec &eigval, cx_mat &eigvec, cx_mat projector[16])
{
    complex<double> i(0.0, 1.0);
    int N_qubit=5;
    cx_mat I=eye<cx_mat>(2,2);
    cx_mat sigmaz={{(1.0+i*0.0),0},{0,-(1.0+i*0.0)}};
    cx_mat H_total(32,32,fill::zeros);

    for (int u=0; u<N_qubit-1; ++u)
    {
        for (int v=0; v<N_qubit-1-u; ++v)
        {
            int w=N_qubit-2-v-u;
            cx_mat Hinteraction=tensor((1.0+i*0.0)*eye(pow(2,u),pow(2,u)),
                pow(v+1,-alpha_int)*tensor(0.5*(I-sigmaz),eye(pow(2,v),pow(2,v)),0.5*(I-sigmaz)),
                (1.0+i*0.0)*eye(pow(2,w),pow(2,w)));
            H_total+=Hinteraction;
        }
    }
    eig_sym(eigval,eigvec,H_total);

    cx_cube p1=proj(1.0,0.0);
    cx_cube p2[2]={proj(1.0,-alpha),proj(1.0,alpha)};
    cx_cube p3[2]={proj(1.0,-beta),proj(1.0,beta)};
    cx_cube p4[2]={proj(1.0,-gamma),proj(1.0,gamma)};
    for (int s1=0; s1<2; ++s1)
    for (int s2=0; s2<2; ++s2)
    for (int s3=0; s3<2; ++s3)
    for (int s4=0; s4<2; ++s4)
    {
        int s=8*s1+4*s2+2*s3+s4;
        projector[s]=tensor(p1.slice(s1),p2[s1].slice(s2),
            p3[s2].slice(s3),p4[(s1+s3)%2].slice(s4),I);
    }
}

// At each time, calculate each measurement result only once.
// score[s][x][z] stores its fidelity contribution for the four Pauli corrections.
void prepare_scores(double time, const vec &eigval, const cx_mat &eigvec,
                    const cx_mat rho_total[3], const cx_mat projector[16],
                    const cx_mat target[3], const cx_mat correction[2][2],
                    double score[16][2][2])
{
    complex<double> i(0.0,1.0);
    cx_mat u_total=eigvec*diagmat(exp(-i*time*eigval))*eigvec.t();
    cx_mat rho_o[3];
    for (int k=0; k<3; ++k)
        rho_o[k]=u_total*rho_total[k]*u_total.t();

    for (int s=0; s<16; ++s)
    {
        cx_mat rho[3];
        for (int k=0; k<3; ++k)
        {
            cx_mat rho_out=projector[s]*rho_o[k]*projector[s].t();
            rho[k]=TrX(rho_out,{1,2,3,4});
        }
        for (int x=0; x<2; ++x)
        for (int z=0; z<2; ++z)
        {
            score[s][x][z]=0.0;
            for (int k=0; k<3; ++k)
                score[s][x][z]+=real(trace(target[k]*correction[x][z]*rho[k]*correction[x][z].t()))/12.0;
        }
    }
}

int main()
{	

	// double alpha_int = 1.5;
	// ofstream out("cu_I_time_"+to_string(alpha_int)+".dat");
	ofstream out_t("T_alpha_time.dat");

	// double alpha=M_PI/2.0,	beta=M_PI/2.0,	gamma=M_PI/2.0, delta=M_PI/2.0;

	double alpha=0.0, beta=M_PI/4.0,	gamma=0.0, delta=0.0;

	// double alpha=0.0, beta=0.0, gamma=0.0, delta=0.0;
	
	

	complex<double> i(0.0, 1.0);
	cx_mat sigmax={{0,(1.0+i*0.0)},{(1.0+i*0.0),0}};     //sigma x
    cx_mat sigmay={{0,-i},{i,0}};  //sigma y
 	cx_mat sigmaz={{(1.0+i*0.0),0},{0,-(1.0+i*0.0)}};     // sigma z
 
	imat cu(631,10,fill::zeros);

	double lambda=1.0;

	cout<<"lambda = "<<lambda<<endl;
	cout<<"alpha = "<<alpha<<endl;
	cout<<"beta = "<<beta<<endl;
	cout<<"gamma = "<<gamma<<endl;
	cout<<"delta = "<<delta<<endl;

    vec eigval;
    cx_mat eigvec, projector[16];

    cx_vec zerox(2,fill::ones);
    zerox/=sqrt(2.0);
    cx_vec environment=tensor_pow(zerox,4);
    cx_mat environment_rho=environment*environment.t();
    cx_mat pauli[3]={sigmax,sigmay,sigmaz};
    cx_mat rho_total[3], target[3];
    cx_mat rotation=rot_unit(alpha,beta,gamma,delta);
    for (int k=0; k<3; ++k)
    {
        rho_total[k]=tensor(pauli[k],environment_rho);
        target[k]=rotation*pauli[k]*rotation.t();
    }
    // X squared and Z squared are identity, so only parity matters.
    cx_mat correction[2][2];
    correction[0][0]=eye<cx_mat>(2,2);
    correction[1][0]=sigmax;
    correction[0][1]=sigmaz;
    correction[1][1]=sigmax*sigmaz;
    double score[16][2][2];

	for (int ia = 0; ia <=600; ++ia)
	{	
		double alpha_int=ia*0.01;
		prepare_channel(alpha_int,alpha,beta,gamma,eigval,eigvec,projector);

		for (int it= 0; it<=630; it++)
		{
			double time=it*0.01;
			double max_fid=0.0;
	        prepare_scores(time,eigval,eigvec,rho_total,projector,target,correction,score);
			for (int c1 = 0; c1 < 2; ++c1)
			for (int c2 = 0; c2 < 2; ++c2)
			for (int c3 = 0; c3 < 2; ++c3)
			for (int c4 = 0; c4 < 2; ++c4)
			for (int c5 = 0; c5 < 2; ++c5)
			for (int d1 = 0; d1 < 2; ++d1)
			for (int d2 = 0; d2 < 2; ++d2)									
			for (int d3 = 0; d3 < 2; ++d3)										
			for (int d4 = 0; d4 < 2; ++d4)																				
			for (int d5 = 0; d5 < 2; ++d5)
			{
                double fid=0.5;
                for (int s1=0; s1<2; ++s1)
                for (int s2=0; s2<2; ++s2)
                for (int s3=0; s3<2; ++s3)
                for (int s4=0; s4<2; ++s4)
                {
                    int s=8*s1+4*s2+2*s3+s4;
                    int x=(c1*s1+c2*s2+c3*s3+c4*s4+c5)%2;
                    int z=(d1*s1+d2*s2+d3*s3+d4*s4+d5)%2;
                    fid+=score[s][x][z];
                }

		        if (fid>max_fid)
		        {
		        	max_fid=fid;										     
		        	cu(it,0)=c1;	cu(it,1)=c2;	cu(it,2)=c3;	cu(it,3)=c4;	cu(it,4)=c5;
		        	cu(it,5)=d1;	cu(it,6)=d2;	cu(it,7)=d3;	cu(it,8)=d4;	cu(it,9)=d5;
		        	
			    }
			}

			out_t<<alpha_int<<"\t"<<time<<"\t"<<max_fid<<endl;								
				
		}

			
			// out<<cu(it,0)<<"\t"<<cu(it,1)<<"\t"<<cu(it,2)<<"\t"<<cu(it,3)<<"\t"<<cu(it,4)<<"\t"<<cu(it,5)<<"\t"<<cu(it,6)<<"\t"<<cu(it,7)<<"\t"<<cu(it,8)<<"\t"<<cu(it,9)<<endl;

	}
	// cu.save("cu_H.dat", raw_ascii);

return 0;
}