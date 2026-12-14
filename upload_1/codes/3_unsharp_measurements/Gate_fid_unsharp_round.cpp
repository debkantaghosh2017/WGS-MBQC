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

cx_mat meas_out(cx_mat rho5_in,double lambda, ivec cc, ivec dd )
{
	complex<double> i(0.0, 1.0);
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
	cx_mat rho5_output(32, 32, fill::zeros);
	double alpha=M_PI/2.0;
	double beta=M_PI/2.0;
	double gamma=M_PI/2.0;
	double delta=M_PI/2.0;
	for (int s1 = 0; s1 < 2; ++s1)
	{
		for (int s2 = 0; s2 < 2; ++s2)
		{
			for (int s3 = 0; s3 < 2; ++s3)
			{
				for (int s4 = 0; s4 < 2; ++s4)
				{
					ivec ss = {s1,s2,s3,s4,1};
					int sxpow = dot(ss,cc), szpow = dot(ss,dd);
					cx_mat corrunit=tensor(I,I,I,I,powmat(sigmax,sxpow)*powmat(sigmaz,szpow));
					cx_mat projector=tensor(proj(lambda,0.0).slice(s1),proj(lambda,(-alpha)*pow(-1,s1+1)).slice(s2),proj(lambda,(-beta)*pow(-1,s2)).slice(s3),proj(lambda,(-gamma)*pow(-1,s1+s3)).slice(s4),I);	

					cx_mat rho_out= projector*rho5_in*(projector.t());
									
					rho5_output=rho5_output+(corrunit*rho_out*corrunit.t());

				}
			}
		}
	}
	return rho5_output;
}

cx_mat channel_epsilon(cx_mat rho_in,double alpha_int,double lambda, ivec c1, ivec d1, ivec c2, ivec d2)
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

	// cx_mat rho_output(32,32,fill::zeros);

	// for (int round= 1; round < 2; ++round)
	// {

	// 	for (int s1 = 0; s1 < 2; ++s1)
	// 	{
	// 		for (int s2 = 0; s2 < 2; ++s2)
	// 		{
	// 			for (int s3 = 0; s3 < 2; ++s3)
	// 			{
	// 				for (int s4 = 0; s4 < 2; ++s4)
	// 				{
						
	// 					cx_mat corrunit=powmat(sigmax,c1*s1+c2*s2+c3*s3+c4*s4+c5)*powmat(sigmaz,d1*s1+d2*s2+d3*s3+d4*s4+d5);
	// 					cx_mat projector=tensor(proj(lambda,0.0).slice(s1),proj(lambda,(-alpha)*pow(-1,s1+1)).slice(s2),proj(lambda,(-beta)*pow(-1,s2)).slice(s3),proj(lambda,(-gamma)*pow(-1,s1+s3)).slice(s4),I);	

	// 					cx_mat rho_out= projector*rho_o*(projector.t());
										
	// 					rho_output=rho_output+(tensor(I,I,I,I,corrunit)*rho_out*trans(tensor(I,I,I,I,corrunit)));

	// 				}
	// 			}
	// 		}
	// 	}

	// 	rho_o=rho_output;
	// }

	cx_mat rho5_out1 = meas_out(rho_o, lambda, c1, d1);
	cx_mat rho5_out2 = meas_out(rho5_out1, lambda, c2, d2);
	cx_mat rho=TrX(rho5_out2,{1,2,3,4});



	return rho;
}


int main()
{	
	// ofstream out("avg_fid_opt_unsharp_H_1.dat");
	

	complex<double> i(0.0, 1.0);
	cx_mat sigmax={{0,(1.0+i*0.0)},{(1.0+i*0.0),0}};     //sigma x
    cx_mat sigmay={{0,-i},{i,0}};  //sigma y
 	cx_mat sigmaz={{(1.0+i*0.0),0},{0,-(1.0+i*0.0)}};     // sigma z
 
	double alpha=M_PI/2.0;
	double beta=M_PI/2.0;
	double gamma=M_PI/2.0;
	double delta=M_PI/2.0;

	double lambda=0.95;

	cout<<"lambda = "<<lambda<<endl;
	cout<<"alpha = "<<alpha<<endl;
	cout<<"beta = "<<beta<<endl;
	cout<<"gamma = "<<gamma<<endl;
	cout<<"delta = "<<delta<<endl;
	

	int c1,c2,c3,c4,c5,d1,d2,d3,d4,d5;
 	imat cu(601,10);
 	ifstream myfile("cu_H.dat");

 	for (int ir = 0; ir <= 600; ++ir)
 	{
 		for (int ic = 0; ic <10; ++ic)
 		{
 			myfile>>cu(ir,ic);
 		}
 	}


	ivec CC1={cu(400,0),cu(400,1),cu(400,2),cu(400,3),cu(400,4)};
	ivec DD1={cu(400,5),cu(400,6),cu(400,7),cu(400,8),cu(400,9)};
	//ivec cu(10);

	// for (int ia= 0; ia<=4; ia++)
	// {
		double alpha_int = 4.0;
		double max_fid=0.0;
		for (int c1 = 0; c1 < 2; ++c1)
		{
			for (int c2 = 0; c2 < 2; ++c2)
			{
				for (int c3 = 0; c3 < 2; ++c3)
				{
					for (int c4 = 0; c4 < 2; ++c4)
					{
						for (int c5 = 0; c5 < 2; ++c5)
						{
							for (int d1 = 0; d1 < 2; ++d1)
							{
								for (int d2 = 0; d2 < 2; ++d2)
								{
									for (int d3 = 0; d3 < 2; ++d3)
									{
										for (int d4 = 0; d4 < 2; ++d4)
										{									
											for (int d5 = 0; d5 < 2; ++d5)
											{
												complex<double> fid1,fid2,fid3;
												ivec CC2={c1,c2,c3,c4,c5};
												ivec DD2={d1,d2,d3,d4,d5};
												fid1=trace(rot_unit(alpha,beta,gamma,delta)*sigmax*rot_unit(alpha,beta,gamma,delta).t()*channel_epsilon(sigmax,alpha_int,lambda,CC1,DD1,CC2,DD2));
												fid2=trace(rot_unit(alpha,beta,gamma,delta)*sigmay*rot_unit(alpha,beta,gamma,delta).t()*channel_epsilon(sigmay,alpha_int,lambda,CC1,DD1,CC2,DD2));
												fid3=trace(rot_unit(alpha,beta,gamma,delta)*sigmaz*rot_unit(alpha,beta,gamma,delta).t()*channel_epsilon(sigmaz,alpha_int,lambda,CC1,DD1,CC2,DD2));
												double fid=real((1.0/2.0)+(1.0/12.0)*(fid1+fid2+fid3));  //fidelity

										        if (fid>max_fid)
										        {
										        	max_fid=fid;
										        	
											    }

											}
										}
									}
								}
							}
						}
					}
				}
			}
		}

		cout<<alpha_int<<"\t"<<max_fid<<endl;
		// out<<alpha_int<<"\t"<<max_fid<<endl;

	// }


// cu(0)=c1;
// cu(1)=c2;
// cu(2)=c3;
// cu(3)=c4;
// cu(4)=c5;
// cu(5)=d1;
// cu(6)=d2;
// cu(7)=d3;
// cu(8)=d4;
// cu(9)=d5;




return 0;
}



// ofstream out("avg_fid_opt_unsharp_2_H_0_75_new.dat");


	// 				cx_mat corrunit=powmat(sigmax,c1*s1+c2*s2+c3*s3+c4*s4+c5)*powmat(sigmaz,d1*s1+d2*s2+d3*s3+d4*s4+d5);
						
	// 				// for (int round= 1; round <= round_m; ++round)
	// 				// 	{	
	// 						// double lambda=unsharp(round-1);
	// 						// double lambda=unsharp(1);
	// 						// double lambda=1.0;

	// 						cx_mat projector=tensor(proj(1.0,0.0).slice(s1),proj(1.0,(-alpha)*pow(-1,s1+1)).slice(s2),proj(1.0,(-beta)*pow(-1,s2)).slice(s3),proj(1.0,(-gamma)*pow(-1,s1+s3)).slice(s4),I);
	// 						rho_out= projector*rho_out*(projector.t());
	// 					// }
	// 				cx_mat rho=TrX(rho_out,{1,2,3,4});			
	// 				rho_output=rho_output+(corrunit*rho*trans(corrunit));









// cu(0)=c1;
// cu(1)=c2;
// cu(2)=c3;
// cu(3)=c4;
// cu(4)=c5;
// cu(5)=d1;
// cu(6)=d2;
// cu(7)=d3;
// cu(8)=d4;
// cu(9)=d5;




