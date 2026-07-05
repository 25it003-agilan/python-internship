import pandas as pd
import matplotlib.pyplot as plt
from fpdf import FPDF
import os

# ==========================================
# 1. DATA GENERATION & READING
# ==========================================
def create_dummy_data():
    """Creates a sample CSV file if it doesn't exist."""
    if not os.path.exists('sales_data.csv'):
        data = {
            'Product': ['Laptop', 'Smartphone', 'Tablet', 'Smartwatch', 'Headphones', 
                        'Laptop', 'Smartphone', 'Tablet', 'Smartwatch', 'Headphones'],
            'Category': ['Electronics', 'Electronics', 'Electronics', 'Accessories', 'Accessories',
                         'Electronics', 'Electronics', 'Electronics', 'Accessories', 'Accessories'],
            'Sales': [1200, 800, 400, 150, 100, 1300, 850, 450, 160, 120],
            'Profit': [300, 200, 100, 50, 40, 350, 220, 110, 55, 45]
        }
        df = pd.DataFrame(data)
        df.to_csv('sales_data.csv', index=False)
        print("Created 'sales_data.csv'")

def read_and_analyze_data():
    """Reads the CSV and performs analysis."""
    df = pd.read_csv('sales_data.csv')
    
    # Analysis
    total_sales = df['Sales'].sum()
    total_profit = df['Profit'].sum()
    avg_sales = df['Sales'].mean()
    top_category = df.groupby('Category')['Sales'].sum().idxmax()
    
    # Group data for chart and table
    category_sales = df.groupby('Category')['Sales'].sum().reset_index()
    
    summary = {
        'Total Sales': f"${total_sales:,}",
        'Total Profit': f"${total_profit:,}",
        'Average Sales': f"${avg_sales:,.2f}",
        'Top Category': top_category
    }
    
    return df, category_sales, summary

# ==========================================
# 2. VISUALIZATION (For the PDF)
# ==========================================
def create_chart(category_sales):
    """Creates a bar chart and saves it as an image."""
    plt.figure(figsize=(8, 4))
    plt.bar(category_sales['Category'], category_sales['Sales'], color='#4C72B0', edgecolor='black')
    plt.title('Total Sales by Category', fontsize=14, fontweight='bold')
    plt.xlabel('Category', fontsize=12)
    plt.ylabel('Sales ($)', fontsize=12)
    plt.tight_layout()
    
    chart_path = 'temp_chart.png'
    plt.savefig(chart_path, dpi=150)
    plt.close()
    return chart_path

# ==========================================
# 3. PDF REPORT GENERATION
# ==========================================
class PDFReport(FPDF):
    def header(self):
        # Add a header to every page
        self.set_font('Helvetica', 'B', 15)
        self.cell(0, 10, 'Sales Analytics Report', 0, 1, 'C')
        self.ln(5)
        # Draw a line
        self.set_draw_color(0, 0, 0)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(10)

    def footer(self):
        # Add a footer with page numbers
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}/{{nb}}', 0, 0, 'C')

    def add_summary_section(self, summary):
        self.set_font('Helvetica', 'B', 12)
        self.cell(0, 10, '1. Executive Summary', 0, 1)
        self.set_font('Helvetica', '', 10)
        
        for key, value in summary.items():
            self.cell(0, 8, f"- {key}: {value}", 0, 1)
        self.ln(5)

    def add_chart_section(self, chart_path):
        self.set_font('Helvetica', 'B', 12)
        self.cell(0, 10, '2. Visual Analytics', 0, 1)
        self.ln(2)
        
        # Add the saved matplotlib image
        if os.path.exists(chart_path):
            self.image(chart_path, x=10, w=190)
            self.ln(5)
            os.remove(chart_path) # Clean up temp file
        else:
            self.cell(0, 10, "Chart generation failed.", 0, 1)
        self.ln(5)

    def add_data_table(self, df):
        self.set_font('Helvetica', 'B', 12)
        self.cell(0, 10, '3. Detailed Data Breakdown', 0, 1)
        self.ln(2)
        
        # Table Header
        self.set_font('Helvetica', 'B', 10)
        self.set_fill_color(200, 220, 255) # Light blue header
        col_widths = [50, 40, 40, 40]
        headers = ['Product', 'Category', 'Sales ($)', 'Profit ($)']
        
        for i, header in enumerate(headers):
            self.cell(col_widths[i], 10, header, 1, 0, 'C', True)
        self.ln()
        
        # Table Data
        self.set_font('Helvetica', '', 9)
        for index, row in df.iterrows():
            self.cell(col_widths[0], 8, str(row['Product']), 1)
            self.cell(col_widths[1], 8, str(row['Category']), 1)
            self.cell(col_widths[2], 8, f"${row['Sales']}", 1, 0, 'R')
            self.cell(col_widths[3], 8, f"${row['Profit']}", 1, 0, 'R')
            self.ln()

def generate_pdf(df, category_sales, summary):
    """Generates the final PDF report."""
    pdf = PDFReport()
    pdf.alias_nb_pages()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    # Add sections to the PDF
    pdf.add_summary_section(summary)
    
    chart_path = create_chart(category_sales)
    pdf.add_chart_section(chart_path)
    
    pdf.add_data_table(df)
    
    # Save the PDF
    output_filename = 'Sales_Report.pdf'
    pdf.output(output_filename)
    print(f"\nSuccess! PDF report generated: '{output_filename}'")

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    print("Starting Data Analysis and PDF Generation...\n")
    
    # 1. Create and read data
    create_dummy_data()
    df, category_sales, summary = read_and_analyze_data()
    
    # 2. Generate Report
    generate_pdf(df, category_sales, summary)