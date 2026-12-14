#include <iostream>
#include <armadillo>
#include <nlopt.hpp>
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

cx_mat channel_epsilon(cx_mat rho_in,double alpha_int,double lambda)
{

	complex<double> i(0.0, 1.0);

	int N_qubit=5;
	double time=M_PI;

	cx_mat sigmax={{0,(1.0+i*0.0)},{(1.0+i*0.0),0}};     //sigma x
    cx_mat sigmay={{0,-i},{i,0}};  //sigma y
 	cx_mat sigmaz={{(1.0+i*0.0),0},{0,-(1.0+i*0.0)}};     // sigma z
    vec zero={1,0}; //eigen vector of sigma z corresponding to eigen value zero = |0>
	vec one={0,1};  //     |1>
	cx_vec zerox=(1.0/sqrt(2.0))*(1.0+i*0.0)*(zero+one);  //eigen vector of sigma x corresponding to eigen value zero = |+>
	cx_vec onex=(1.0+i*0.0)*(1/sqrt(2.0))*(zero-one);  //      |->
	cx_vec zeroy=(1/sqrt(2))*(1.0+i*0.0)*(zero+i*one);  //eigen vector of sigma y crosponding to eigen value zero = |y+>
	cx_vec oney=(1/sqrt(2))*(1.0+i*0.0)*(zero-i*one);  //       |y->
	cx_mat I =(1.0+i*0.0)*eye(2,2); // Identity matrix

	double alpha=M_PI/2.0;
	double beta=M_PI/2.0;
	double gamma=M_PI/2.0;
	double delta=M_PI/2.0;


	cx_mat rho_total=tensor(rho_in,tensor_pow(zerox,N_qubit-1)*(tensor_pow(zerox,N_qubit-1).t()));
	cx_mat H_total(pow(2,N_qubit),pow(2,N_qubit),fill::zeros);
	

	for(int u=0;u<N_qubit-1;u++)
	{
	
		for(int v=0;v<N_qubit-1-u;v++)
		{

			int w=N_qubit-2-v-u;
			cx_mat Hinteraction=tensor((1.0+i*0.0)*eye(pow(2,u),pow(2,u)),(pow(v+1,-alpha_int)*tensor(0.5*(I-sigmaz),eye(pow(2,v),pow(2,v)),0.5*(I-sigmaz))),(1.0+i*0.0)*eye(pow(2,w),pow(2,w)));
			H_total=H_total+Hinteraction;

		}
	}
	vec eigval;
	cx_mat eigvec;
	eig_sym( eigval, eigvec, H_total );
	cx_mat u_total=eigvec*diagmat(exp(-i*time*eigval))*eigvec.t();
	cx_mat rho_o=u_total*rho_total*(u_total.t());

	cx_mat rho_output(2,2,fill::zeros);
	for (int s1 = 0; s1 < 2; ++s1)
	{
		for (int s2 = 0; s2 < 2; ++s2)
		{
			for (int s3 = 0; s3 < 2; ++s3)
			{
				for (int s4 = 0; s4 < 2; ++s4)
				{
					// int s1=0;
					// int s2=0;
					// int s3=0;
					// int s4=0;

					int s = pow(2,3)*s1+pow(2,2)*s2+pow(2,1)*s3+s4;
					cx_mat corrunit=powmat(sigmax,s2+s4)*powmat(sigmaz,s1+s3+1);
					cx_mat projector=tensor(proj(lambda,0.0).slice(s1),proj(1.0,(-alpha)*pow(-1,s1+1)).slice(s2),proj(1.0,(-beta)*pow(-1,s2)).slice(s3),proj(1.0,(-gamma)*pow(-1,s1+s3)).slice(s4),I);	
					cx_mat rho_out= projector*rho_o*(projector.t());
					cx_mat rho=TrX(rho_out,{1,2,3,4});			
					rho_output=rho_output+(corrunit*rho*trans(corrunit));

				}
			}
		}
	}

	return rho_output;
}


int main()
{	

	ofstream out("avg_fid_channel_H_unsharp_0_95.dat");

	complex<double> i(0.0, 1.0);
	cx_mat sigmax={{0,(1.0+i*0.0)},{(1.0+i*0.0),0}};     //sigma x
    cx_mat sigmay={{0,-i},{i,0}};  						 //sigma y
 	cx_mat sigmaz={{(1.0+i*0.0),0},{0,-(1.0+i*0.0)}};    //sigma z
    
	double alpha=M_PI/2.0;
	double beta=M_PI/2.0;
	double gamma=M_PI/2.0;
	double delta=M_PI/2.0;


	double lambda=0.95;


	for (int ia= 0; ia<=400; ia++)
	{	

	complex<double> fid1,fid2,fid3;
	double alpha_int = ia*0.01;
	fid1=trace(rot_unit(alpha,beta,gamma,delta)*sigmax*rot_unit(alpha,beta,gamma,delta).t()*channel_epsilon(sigmax,alpha_int,lambda));
	fid2=trace(rot_unit(alpha,beta,gamma,delta)*sigmay*rot_unit(alpha,beta,gamma,delta).t()*channel_epsilon(sigmay,alpha_int,lambda));
	fid3=trace(rot_unit(alpha,beta,gamma,delta)*sigmaz*rot_unit(alpha,beta,gamma,delta).t()*channel_epsilon(sigmaz,alpha_int,lambda));
	double fid=real((1.0/2.0)+(1.0/12.0)*(fid1+fid2+fid3));  //fidelity
	cout<<alpha_int<<"\t"<<fid<<endl;
	out<<alpha_int<<"\t"<<fid<<endl;
	}



return 0;
}