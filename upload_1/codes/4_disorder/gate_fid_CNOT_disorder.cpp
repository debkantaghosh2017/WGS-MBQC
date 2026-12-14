#include <iostream>
#include <armadillo>
#include <nlopt.hpp>
#include <QIClib>

using namespace std;
using namespace arma;
using namespace qic;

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



cx_cube proj(double lambda,double eta)
{	

	cx_vec zero_eta=(1.0/sqrt(2.0))*(1.0+i*0.0)*(zero+exp(i*eta)*one);  
	cx_vec one_eta=(1.0+i*0.0)*(1/sqrt(2.0))*(zero-exp(i*eta)*one); 
	cx_mat I =(1.0+i*0.0)*eye(2,2);
	cx_cube proj_meas(2,2,2);
	proj_meas.slice(0)=sqrtmat(lambda*tensor(zero_eta,trans(zero_eta))+0.5*(1.0-lambda)*I);
	proj_meas.slice(1)=sqrtmat(lambda*tensor(one_eta,trans(one_eta))+0.5*(1.0-lambda)*I);

	return proj_meas;

}


cx_mat channel_epsilon(cx_mat rho_in,double alpha, double sigma)

{

	double time=M_PI;
	double lambda=1.0;
	
	cx_mat Uint= {{1.0,0,0,0},{0,1.0,0,0},{0,0,1.0,0},{0,0,0,-1.0}};//U12, U23
	cx_mat U24=expmat(-i*(M_PI/4.0)*(tensor(I,I,I)-tensor(sigmaz,I,I)-tensor(I,I,sigmaz)+tensor(sigmaz,I,sigmaz)));

	cx_mat U34=expmat(-i*(M_PI/4.0)*(1.0/pow(sqrt(2.0),alpha))*randn(distr_param(1.0,sigma))*(tensor(I,I)-tensor(sigmaz,I)-tensor(I,sigmaz)+tensor(sigmaz,sigmaz)));
	cx_mat U14=expmat(-i*(M_PI/4.0)*(1.0/pow(sqrt(2.0),alpha))*randn(distr_param(1.0,sigma))*(tensor(I,I,I,I)-tensor(sigmaz,I,I,I)-tensor(I,I,I,sigmaz)+tensor(sigmaz,I,I,sigmaz)));
	cx_mat U13=expmat(-i*(M_PI/4.0)*(1.0/pow(2.0,alpha))*randn(distr_param(1.0,sigma))*(tensor(I,I,I)-tensor(sigmaz,I,I)-tensor(I,I,sigmaz)+tensor(sigmaz,I,sigmaz)));

	cx_mat S24=(tensor(tensor(zero,trans(zero)),I,I)+tensor(tensor(one,trans(one)),I,sigmax))*(tensor(I,I,tensor(zero,trans(zero)))+tensor(sigmax,I,tensor(one,trans(one))))*(tensor(tensor(zero,trans(zero)),I,I)+tensor(tensor(one,trans(one)),I,sigmax));

	cx_mat unitary= tensor(Uint,I,I)*tensor(I,Uint,I)*tensor(I,U24)*tensor(U13,I)*tensor(I,I,U34)*U14*tensor(I,S24);
	cx_mat rho_total=tensor(rho_in,tensor(zerox,zerox)*(tensor(zerox,zerox).t()));
	cx_mat rho_o=unitary*rho_total*(unitary.t());

	cx_mat rho_output(4,4,fill::zeros);

	for (int s1 = 0; s1 < 2; ++s1)
	{
		for (int s2 = 0; s2 < 2; ++s2)
		{
			
			cx_mat corrunit=tensor(powmat(sigmaz,s1)*powmat(sigmax,s2),powmat(sigmaz,s1));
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


	cx_mat Z_HW(d,d,fill::zeros);	cx_mat X_HW(d,d,fill::zeros);

	complex<double> omega=exp(i*2.0*(M_PI/d));

	cx_vec dia(d);	cx_vec up_dia(d-1);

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

	
	// ofstream out("gate_fid_CNOT_dis_0_01.dat");

	double sigma=0.1;


	cx_mat rot_unit=tensor(I,tensor(zero,trans(zero)))+tensor(sigmax,tensor(one,trans(one)));
	int num_j1=1000;

	for (int ia= 601; ia < 1201; ia++)
	{
		// int ia=10000;	
		double alpha=ia*0.01;
		double Fidelity=0.0;
		for(int j1=0;j1<num_j1;j1++)
		{

			
			complex<double> fid(0.0,0.0);
			for (int kk = 0; kk < 16; ++kk)
			{
				cx_mat U_in = HW_basis(4).slice(kk);
				cx_mat U_out = channel_epsilon(U_in,alpha,sigma);
				fid=fid+trace(rot_unit*U_in.t()*rot_unit.t()*U_out);
			}

			double fidelity=real((1.0/5.0)+(fid/80.0));
			Fidelity+=fidelity;

		}
		Fidelity=Fidelity/num_j1;

		// out<<alpha<<"\t"<<Fidelity<<endl;
		cout<<alpha<<"\t"<<Fidelity<<endl;	
				
	}

    	return 0;
}