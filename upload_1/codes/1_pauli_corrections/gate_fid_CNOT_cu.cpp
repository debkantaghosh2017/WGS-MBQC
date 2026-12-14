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


cx_mat channel_epsilon(cx_mat rho_in,double alpha, int c1,int c2,int c3,int d1,int d2,int d3,int e1,int e2,int e3,int f1,int f2,int f3)

{

	complex<double> i(0.0, 1.0);
	cx_mat sigmax={{0,1.0+i*0.0},{1,0}};     //sigma x
    cx_mat sigmay={{0,-i},{i,0}};  //sigma y
 	cx_mat sigmaz={{1.0+i*0.0,0},{0,-1}};     // sigma z
    vec zero={1,0}; //eigen vector of sigma z corresponding to eigen value zero = |0>
	vec one={0,1};  //     |1>
	cx_vec zerox=(1.0/sqrt(2.0))*(1.0+i*0.0)*(zero+one);  //eigen vector of sigma x corresponding to eigen value zero = |+>
	cx_vec onex=(1.0+i*0.0)*(1/sqrt(2.0))*(zero-one);  //      |->
	cx_vec zeroy=(1/sqrt(2))*(1.0+i*0.0)*(zero+i*one);  //eigen vector of sigma y crosponding to eigen value zero = |y+>
	cx_vec oney=(1/sqrt(2))*(1.0+i*0.0)*(zero-i*one);  //       |y->
	cx_mat I =(1.0+i*0.0)*eye(2,2); // Identity matrix

	int N_qubit=4;
	double time=M_PI;
	double lambda=0.75;


	
	cx_mat Uint= {{1.0,0,0,0},{0,1.0,0,0},{0,0,1.0,0},{0,0,0,-1.0}};//U12, U23
	cx_mat U24=expmat(-i*(M_PI/4.0)*(tensor(I,I,I)-tensor(sigmaz,I,I)-tensor(I,I,sigmaz)+tensor(sigmaz,I,sigmaz)));
	cx_mat S24=(tensor(tensor(zero,trans(zero)),I,I)+tensor(tensor(one,trans(one)),I,sigmax))*(tensor(I,I,tensor(zero,trans(zero)))+tensor(sigmax,I,tensor(one,trans(one))))*(tensor(tensor(zero,trans(zero)),I,I)+tensor(tensor(one,trans(one)),I,sigmax));
	cx_mat U34=expmat(-i*(M_PI/4.0)*(1.0/pow(sqrt(2.0),alpha))*(tensor(I,I)-tensor(sigmaz,I)-tensor(I,sigmaz)+tensor(sigmaz,sigmaz)));
	cx_mat U14=expmat(-i*(M_PI/4.0)*(1.0/pow(sqrt(2.0),alpha))*(tensor(I,I,I,I)-tensor(sigmaz,I,I,I)-tensor(I,I,I,sigmaz)+tensor(sigmaz,I,I,sigmaz)));
	cx_mat U13=expmat(-i*(M_PI/4.0)*(1.0/pow(2.0,alpha))*(tensor(I,I,I)-tensor(sigmaz,I,I)-tensor(I,I,sigmaz)+tensor(sigmaz,I,sigmaz)));
	cx_mat unitary= tensor(Uint,I,I)*tensor(I,Uint,I)*tensor(I,U24)*tensor(U13,I)*tensor(I,I,U34)*U14*tensor(I,S24);
	// cx_mat unitary= tensor(Uint,I,I)*tensor(I,Uint,I)*tensor(I,U24)*tensor(I,S24);
	cx_mat rho_total=tensor(rho_in,tensor_pow(zerox,N_qubit-2)*(tensor_pow(zerox,N_qubit-2).t()));
	cx_mat rho_o=unitary*rho_total*(unitary.t());

	cx_mat rho_output(4,4,fill::zeros);

	for (int s1 = 0; s1 < 2; ++s1)
	{
		for (int s2 = 0; s2 < 2; ++s2)
		{
			
	
			cx_mat corrunit=tensor(powmat(sigmaz,c1*s1+c2*s2+c3)*powmat(sigmax,d1*s1+d2*s2+d3),powmat(sigmaz,e1*s1+e2*s2+e3)*powmat(sigmax,f1*s1+f2*s2+f3));
			cx_mat projector=tensor(proj(lambda,0).slice(s1),proj(lambda,0).slice(s2),I,I);
			cx_mat rho_out= projector*rho_o*(projector.t());
			cx_mat rho=TrX(rho_out,{1,2,});			
			rho_output=rho_output+(corrunit*rho*trans(corrunit));

			
		}
	}


	return rho_output;

}


cx_cube HW_basis(int d)
{

	complex<double> i(0.0, 1.0);
	cx_mat sigmax={{0,1.0+i*0.0},{1,0}};     //sigma x
    cx_mat sigmay={{0,-i},{i,0}};  //sigma y
 	cx_mat sigmaz={{1.0+i*0.0,0},{0,-1}};     // sigma z
    vec zero={1,0}; //eigen vector of sigma z corresponding to eigen value zero = |0>
	vec one={0,1};  //     |1>
	cx_vec zerox=(1.0/sqrt(2.0))*(1.0+i*0.0)*(zero+one);  //eigen vector of sigma x corresponding to eigen value zero = |+>
	cx_vec onex=(1.0+i*0.0)*(1/sqrt(2.0))*(zero-one);  //      |->
	cx_vec zeroy=(1/sqrt(2))*(1.0+i*0.0)*(zero+i*one);  //eigen vector of sigma y crosponding to eigen value zero = |y+>
	cx_vec oney=(1/sqrt(2))*(1.0+i*0.0)*(zero-i*one);  //       |y->
	cx_mat I =(1.0+i*0.0)*eye(2,2); // Identity matrix



	cx_mat Z_HW(d,d,fill::zeros);
	cx_mat X_HW(d,d,fill::zeros);

	complex<double> omega=exp(i*2.0*(M_PI/d));

	cx_vec dia(d);
	cx_vec up_dia(d-1);

	for (int k= 0; k < d; ++k)
	{
		dia(k)=pow(omega,k);
		if (k!=d-1)	up_dia(k)=1.0;
	}

	Z_HW.diag()=dia;
	X_HW.diag(1)=up_dia;
	X_HW(d-1,0)=1.0;

	cx_cube Ubasis(d,d,d*d);
	

	for (int p = 0; p < d; ++p)
	{
		for (int q = 0; q < d; ++q)
		{
			Ubasis.slice(d*p+q)=pow(omega,-(p*q)/2.0)*powmat(Z_HW,p)*powmat(X_HW,q);
		}
	}
	
	return Ubasis;

}



int main()
{	

	
	// ofstream out("gate_fid_CNOT_sharp.dat");
	ofstream out("gate_fid_CNOT_unsharp_0_75.dat");


	imat cu(601,12);

	complex<double> i(0.0, 1.0);
	cx_mat sigmax={{0,1.0+i*0.0},{1,0}};     //sigma x
    cx_mat sigmay={{0,-i},{i,0}};  //sigma y
 	cx_mat sigmaz={{1.0+i*0.0,0},{0,-1}};     // sigma z
    vec zero={1,0}; //eigen vector of sigma z corresponding to eigen value zero = |0>
	vec one={0,1};  //     |1>
	cx_vec zerox=(1.0/sqrt(2.0))*(1.0+i*0.0)*(zero+one);  //eigen vector of sigma x corresponding to eigen value zero = |+>
	cx_vec onex=(1.0+i*0.0)*(1/sqrt(2.0))*(zero-one);  //      |->
	cx_vec zeroy=(1/sqrt(2))*(1.0+i*0.0)*(zero+i*one);  //eigen vector of sigma y crosponding to eigen value zero = |y+>
	cx_vec oney=(1/sqrt(2))*(1.0+i*0.0)*(zero-i*one);  //       |y->
	cx_mat I =(1.0+i*0.0)*eye(2,2); // Identity matrix


	cx_mat rot_unit=tensor(I,tensor(zero,trans(zero)))+tensor(sigmax,tensor(one,trans(one)));



	// cx_cube corr_unit(4,4,16); // corrective unitary set
	// corr_unit.slice(0)=tensor(I,I);
	// corr_unit.slice(1)=tensor(sigmax,I);
	// corr_unit.slice(2)=tensor(sigmaz,I);
	// corr_unit.slice(3)=tensor(sigmaz*sigmax,I);

	// corr_unit.slice(4)=tensor(I,sigmax);
	// corr_unit.slice(5)=tensor(sigmax,sigmax);
	// corr_unit.slice(6)=tensor(sigmaz,sigmax);
	// corr_unit.slice(7)=tensor(sigmaz*sigmax,sigmax);

	// corr_unit.slice(8)=tensor(I,sigmaz);
	// corr_unit.slice(9)=tensor(sigmax,sigmaz);
	// corr_unit.slice(10)=tensor(sigmaz,sigmaz);
	// corr_unit.slice(11)=tensor(sigmaz*sigmax,sigmaz);

	// corr_unit.slice(12)=tensor(I,sigmaz*sigmax);
	// corr_unit.slice(13)=tensor(sigmax,sigmaz*sigmax);
	// corr_unit.slice(14)=tensor(sigmaz,sigmaz*sigmax);
	// corr_unit.slice(15)=tensor(sigmaz*sigmax,sigmaz*sigmax);

	// double alpha=1000;

	int c1, c2, c3,d1, d2, d3, e1, e2, e3, f1, f2, f3;

	c1=1;
	c2=0;
	c3=0;
	d1=0;
	d2=1;
	d3=0;
	e1=1;
	e2=0;
	e3=0;
	f1=0;
	f2=0;
	f3=0;

	  //fidelity



	for (int ia= 0.0; ia < 601; ia++)
	{	

		// int ia=10000;
		double alpha=ia*0.01;
		
		// double max_fid=0.0;
		// for (int c1 = 0; c1 < 2; ++c1)
		// {
		// 	for (int c2 = 0; c2 < 2; ++c2)
		// 	{
		// 		for (int c3 = 0; c3 < 2; ++c3)
		// 		{								
		// 			for (int d1 = 0; d1 < 2; ++d1)
		// 			{
		// 				for (int d2 = 0; d2 < 2; ++d2)
		// 				{
		// 					for (int d3 = 0; d3 < 2; ++d3)
		// 					{
		// 						for (int e1 = 0; e1 < 2; ++e1)
		// 						{									
		// 							for (int e2 = 0; e2 < 2; ++e2)
		// 							{
		// 								for (int e3 = 0; e3 < 2; ++e3)
		// 								{
		// 									for (int f1 = 0; f1 < 2; ++f1)
		// 									{
		// 										for (int f2 = 0; f2 < 2; ++f2)
		// 										{
		// 											for (int f3 = 0; f3 < 2; ++f3)
		// 											{
														complex<double> fid(0.0,0.0);
														for (int kk = 0; kk < 16; ++kk)
														{
															cx_mat U_in = HW_basis(4).slice(kk);
															cx_mat U_out = channel_epsilon(U_in,alpha,c1, c2, c3,d1, d2, d3, e1, e2, e3, f1, f2, f3);
															// fid=fid+trace(rot_unit*U_in.t()*rot_unit.t()*U_out);
															fid=fid+trace(rot_unit*U_in.t()*rot_unit.t()*U_out);
															// fid=fid+trace(rot_unit*U_Weyl_basis(kk)*rot_unit.t()*channel_epsilon(U_Weyl_basis(kk),alpha,c1, c2, c3,d1, d2, d3, e1, e2, e3, f1, f2, f3));


														}


														double fidelity=real((1.0/5.0)+(fid/80.0));

		// 										        if (fidelity>max_fid)
		// 										        {
		// 										        	max_fid=fidelity;
		// 										        	// cu(ia,0)=c1;
		// 										        	// cu(ia,1)=c2;
		// 										        	// cu(ia,2)=c3;
		// 										        	// cu(ia,3)=d1;
		// 										        	// cu(ia,4)=d2;
		// 										        	// cu(ia,5)=d3;
		// 										        	// cu(ia,6)=e1;
		// 										        	// cu(ia,7)=e2;
		// 										        	// cu(ia,8)=e3;
		// 										        	// cu(ia,9)=f1;
		// 										        	// cu(ia,10)=f2;
		// 										        	// cu(ia,11)=f3;
								        	
		// 									        	}	
											        	

		// 										    }
		// 										}
		// 									}
		// 								}
		// 							}
		// 						}
		// 					}
		// 				}
		// 			}
		// 		}
		// 	}
	    // }
	out<<alpha<<"\t"<<fidelity<<endl;
	cout<<alpha<<"\t"<<fidelity<<endl;	
			
	}
		
	
	// cu.save("cu_CNOT3.dat", raw_ascii);

    	return 0;
}